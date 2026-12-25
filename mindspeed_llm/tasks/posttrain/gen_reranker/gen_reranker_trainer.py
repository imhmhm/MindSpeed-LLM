"""Generative reranker trainer (listwise), ms-swift `listwise_reranker` 等价实现。

任务组织(与 ms-swift 对齐, 变长组):
  - 一条样本 = 一个 query 组 = 1 个正样本 + 1~N 个负样本(N<=--reranker-max-negatives),
    共 K_i 条独立序列(真实数据 K_i ∈ [2,6]); collator 产出 [ΣK_i, S] 的 batch,
    并携带 group_sizes[G]; 组内顺序固定(0 号为正样本); 预处理 --emit-labels 的数据
    带逐序列 labels(组内可多正例 / 全正 / 全负, 正例在前), 同一 collator 多吐 labels[ΣK_i];
  - 模型(GPTRerankerModel)对每条序列每个位置输出 yes/no 两个 logit;
  - loss 只取每条序列最后一个有效位置: score = logit(yes) - logit(no);
  - 逐条项的形式由 --reranker-pointwise-form 选(见 loss_func): yes_no(默认)= score 上的 BCE;
    full_vocab = 答案词元上的全词表交叉熵(普通 SFT loss), 此时模型只对每行最后一个有效
    位置输出全词表 logits 的本 TP rank 词表分片 [b, V/tp];
  - 列表式损失的形式由 --reranker-listwise-form 选: ms_swift(默认)= ms-swift
    ListwiseRerankerLoss 的精确移植(在每个正例处拆组, 每个子组一次 softmax CE,
    目标类别 = 子组 0 号 = 该正例, < 2 行的子组跳过, 组内平均); multi_positive =
    -log(正例位置的 softmax 概率之和)(单正例时与 ms_swift 相同); 带 labels 流的数据
    另有 pointwise(逐条 BCE, 严格基线) / pointwise_batchhard(逐条 + batch-hard 铰链) /
    pointwise_softplus(逐条 + softplus 对照)三种损失, 见 loss_func;
  - 逐条类与列表式损失均可另加教师相对监督项(--reranker-teacher-weight > 0, 需预处理的
    teacher_scores 流): 全正 / 全负组里 yes/no 标签给不出组内先后, 用教师分差做同标签网页对的
    单边铰链(Yuanbao-Reranker 的相对监督), 见 loss_func; 列表式形态下纯组没有组内 softmax
    目标, 教师项(pure_groups)是纯组的唯一梯度来源;
  - 指标: 组内 argmax 命中正样本的比例(两种 loss 同口径), 跨 DP + 跨 micro-batch
    的组等权全局平均(与 ms-swift RerankerMetrics 的 MRR/NDCG、Qwen3-Reranker
    部署形态同为排序口径, 无绝对阈值); pointwise 另报逐序列二分类 acc 作辅助
    (绝对校准口径 = ms-swift pointwise acc, 基线 (K-1)/K); 教师项另报 reranker teacher loss /
    teacher active(教师对里铰链仍激活的比例)/ teacher pairs(每组教师对数, 读流的核对项)。
    注意 megatron training_log 只打印均值 > 0 的指标(`if avg > 0.0`): 度量项在一个日志窗口内
    全部不激活时, reranker rank loss / reranker rank active 两项不会出现在日志行里
    (TensorBoard / swanlab 曲线仍有); 此时 reranker loss == reranker pointwise loss。
  
  - 变长组下 batch 行数逐 micro-batch 浮动, 与 PP 的固定通信 shape 不兼容,
    pipeline_model_parallel_size > 1 时显式报错; TP/DP/CP 不受影响
    (CP 沿序列维切分, 与 batch 行数浮动无关)。

"""
from functools import partial
from typing import List

import torch
import torch.nn.functional as F

from megatron.core import mpu, tensor_parallel
from megatron.core.tensor_parallel import vocab_parallel_cross_entropy
from megatron.training import get_args, print_rank_0, get_timers
from megatron.training.utils import (
    get_batch_on_this_cp_rank,
    average_losses_across_data_parallel_group,
)
from megatron.training.training import evaluate_and_print_results
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.yaml_arguments import core_transformer_config_from_yaml
from megatron.core.transformer.spec_utils import import_module
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)

from mindspeed_llm.training.utils import get_tune_attention_mask
from mindspeed_llm.tasks.posttrain.base import BaseTrainer
from mindspeed_llm.tasks.posttrain.gen_reranker.gen_reranker_model import (
    GPTRerankerModel,
    resolve_reranker_token_ids,
    yes_no_from_vocab_shard,
)
from mindspeed_llm.tasks.posttrain.gen_reranker.gen_reranker_dataset import (
    TEACHER_SCORE_MISSING,
    TEACHER_SCORE_SCALE,
)


def pointwise_form(args) -> str:
    """逐条项的形式(--reranker-pointwise-form: yes_no / full_vocab; 旧 args 没有这个键时按 yes_no)。"""
    return getattr(args, 'reranker_pointwise_form', 'yes_no')


def listwise_form(args) -> str:
    """列表式损失的形式(--reranker-listwise-form: ms_swift / multi_positive; 旧 args 没有这个键时按 ms_swift)。"""
    return getattr(args, 'reranker_listwise_form', 'ms_swift')


class RerankerTrainer(BaseTrainer):
    """Listwise generative reranker trainer."""

    def __init__(self):
        if getattr(get_args(), 'pipeline_model_parallel_size', 1) > 1:
            raise NotImplementedError(
                'variable group size is incompatible with the fixed PP communication shape; '
                'use TP/DP only (pipeline-model-parallel-size=1)')
        super().__init__()

    def train(self):
        # --eval-on-start: 训练前先跑一轮 valid eval 作为起点 ckpt 的基线
        # (= ms-swift --eval_on_start true); dataset 侧已同步给 valid 流的
        # epoch 填充需求量加上这一 pass, 不会挤占训练中的 eval。每轮评估
        # (含这次 pre-eval 和训练中的 valid) 后的缓存释放在 megatron
        # evaluate() 末尾统一处理(对所有 stage 生效)
        args = get_args()
        if (getattr(args, 'eval_on_start', False) and args.do_valid
                and args.do_train and not args.skip_train):
            (forward_step_func, model, _, _, _, valid_data_iterator,
             process_non_loss_data_func, config) = self.train_args
            evaluate_and_print_results(
                f'iteration {args.iteration} (pre-train) on validation set',
                forward_step_func, valid_data_iterator, model, args.iteration,
                process_non_loss_data_func, config,
                verbose=True, write_to_tensorboard=True)
        super().train()


    @staticmethod
    def model_provider(pre_process=True, post_process=True):
        args = get_args()
        use_te = args.transformer_impl == "transformer_engine"

        print_rank_0('building reranker GPT model ...')
        if args.yaml_cfg is not None:
            config = core_transformer_config_from_yaml(args, "language_model")
        else:
            config = core_transformer_config_from_args(args)

        if not args.use_mcore_models:
            raise ValueError("Reranker training currently supports mcore only.")

        if args.spec is not None:
            transformer_layer_spec = import_module(args.spec)
        else:
            if use_te:
                transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(
                    args.num_experts, args.moe_grouped_gemm)
            else:
                transformer_layer_spec = get_gpt_layer_local_spec(args.num_experts, args.moe_grouped_gemm)

        return GPTRerankerModel(
            config=config,
            transformer_layer_spec=transformer_layer_spec,
            vocab_size=args.padded_vocab_size,
            max_sequence_length=args.max_position_embeddings,
            pre_process=pre_process,
            post_process=post_process,
            fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
            parallel_output=True,
            share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
            position_embedding_type=args.position_embedding_type,
            rotary_percent=args.rotary_percent,
        )


    @staticmethod
    def get_batch(data_iterator):
        """Generate a batch: [ΣK_i, S] tokens + attention_mask + group_sizes (+ per-sequence labels)."""
        data = next(data_iterator)
        keys = [k for k in ('input_ids', 'attention_mask', 'group_sizes', 'labels',
                           'teacher_scores') if k in data]
        data_type = torch.int64

        data_b = tensor_parallel.broadcast_data(keys, data, data_type)
        tokens = data_b.get('input_ids').long()
        attention_mask_1d = data_b.get('attention_mask').long()
        group_sizes = data_b.get('group_sizes').long()
        # 逐序列 0/1 标签(预处理 --emit-labels); 旧格式数据没有这一项, loss 侧按"每组首行 = 正"
        row_labels = data_b.get('labels')
        # 逐序列教师分(int32 量化值, 预处理 --emit-teacher-scores); 没有这条流时为 None
        teacher_scores = data_b.get('teacher_scores')
        # 每行只留最后一个有效位置: [1,1,...,1,0,..] -> [0,..,1,0,..]
        last_token_position = torch.sum(attention_mask_1d, dim=1) - 1
        last_pos_mask = torch.zeros_like(attention_mask_1d)
        last_pos_mask.scatter_(1, last_token_position.unsqueeze(1), 1)

        batch = {
            'tokens': tokens,
            'last_pos_mask': last_pos_mask,
            'attention_mask': get_tune_attention_mask(attention_mask_1d),
        }
        batch = get_batch_on_this_cp_rank(batch)
        return (batch['tokens'], batch['last_pos_mask'], group_sizes, batch['attention_mask'],
                None, row_labels, teacher_scores)

    def loss_func(self, last_pos_mask: torch.Tensor, group_sizes: torch.Tensor,
                  row_labels, teacher_scores, output_tensor: torch.Tensor):
        """output_tensor: [b, s, 2] yes/no logits (CP 下按 s 分片);
        --reranker-loss-type 选择 listwise(组内 CE, 默认) / pointwise(逐序列 BCE) /
        pointwise_batchhard(逐条 + batch-hard 铰链) / pointwise_softplus(逐条 + softplus 对照);
        逐条类损失另可加教师相对监督项(--reranker-teacher-weight > 0, 需 teacher_scores 流)。

        逐序列标签: 有 labels 流时按流(1 正 / 0 负, 组内可多正例、可全正 / 全负);
        旧格式数据(无 labels 流)按"每组首行 = 正"。组内既有正例又有负例的组叫混合组。
        每组 g 的损失(对 micro-batch 内各组取平均, megatron 再对 micro-batch 取平均):
          listwise(ms_swift):  在每个正例处拆组(子组 = [p_i, p_{i+1}), 最后一个正例到组尾;
                              < 2 行的子组跳过), 每个子组一次 softmax CE(目标 = 子组 0 号 =
                              该正例), 组内对子组平均 —— ms-swift 原样(正例在前时只有最后
                              一个正例带全部负例)
          listwise(multi_positive): -log sum_{p in P_g} softmax(s_g / T)_p  (单正例时 = ms_swift)
          pointwise:          mean_i BCE(s_i, y_i)
          pointwise_batchhard: w_pw * mean_i BCE(s_i, y_i) + w_rank * [m + max_n s_n - min_p s_p]_+ (混合组)
          pointwise_softplus:  w_pw * mean_i BCE(s_i, y_i) + w_rank * mean_{p,n} softplus(m - (s_p - s_n)) (混合组)
        度量项只在混合组上算, 纯组(全正 / 全负)只贡献逐条项(即在全部组的平均里占 0)。

        逐条项的形式(--reranker-pointwise-form): yes_no(默认)= 对数几率差 s 上的 BCE = yes / no
        两类 softmax 交叉熵(ms-swift pointwise_reranker); full_vocab = 每行最后一个有效位置的
        全词表词元交叉熵, 目标词元 yes(标签 1)/ no(标签 0), 即答案词元上的普通 SFT loss
        (Qwen3-Embedding / Yuanbao-Reranker 报告里写的形态)。记 q = 两类 softmax 的概率、
        p = 全词表 softmax 的概率, c = p(yes) + p(no) <= 1, 则 p = c·q, 逐行
        L_full = L_yes_no − log c; 对 (z_yes, z_no) 的梯度 v_full = c·v_yes_no + (c − 1)·e_目标,
        另把其他词元的 logit 各压 p_j: c = 1 时两者完全相同; c < 1 时 yes_no 在目标词元坐标上的
        梯度只有 full_vocab 的 1/c, full_vocab 把 1 − c 的概率质量从其他词元拉回来。
        full_vocab 下模型输出改为每行最后一个有效位置的全词表 logits 的本 TP rank 词表分片
        [b, V/tp](见 gen_reranker_model), yes / no 分数取自同一份 logits 的两列;
        度量项 / 教师项 / 指标的定义不变, 另报 reranker two way loss(同批数据按 yes_no 形态
        会得到的逐条项)/ reranker yesno mass(逐行 c 的均值)。

        教师项(Yuanbao-Reranker 的相对监督, 逐条类损失可用): 全正 / 全负组里 yes/no 标签
        给不出组内先后次序, 改用教师分差。学生分 s 与教师分 t 都是未归一的 logit(yes) −
        logit(no)(没有 sigmoid / softmax / 温度; 盘上的教师分是 round(1000 · t), 读出后
        除回刻度), 所以学生分差与教师分差同量纲。对网页对 (i, j), δ = t_i − t_j,
        |δ| > eps 的对才参与; 教师分高的网页 h、低的网页 l,
        hinge_ij = [min(|δ|, cap) − (s_h − s_l)]_+。
        每组对 hinge 取均值(参与的对数 K_g, 没有对的组记 0), 再对 micro-batch 的全部组
        取均值(分母 G 含没有教师对的组)。
        --reranker-teacher-pairs 选参与的对:
          pure_groups(默认)        纯组(全正 / 全负)里的同标签网页对
          all_groups               全部组(含混合组)里的同标签网页对
          all_groups_plus_pos_neg  再加教师与标签同向的正–负对(δ = t_正 − t_负 > eps,
                                   正例为高分网页); 教师并列或反序的正负对不交给教师
        --reranker-teacher-group-gate(数值门限, 教师分单位, 与 cap / eps 同刻度; 默认 0 = 关,
        判 0 直接跳过全部门的计算)再叠论文式 11 的 E_g 组级门: 混合组里最高负例分至少超出
        最高正例分该门限(max(t_负) >= max(t_正) + gate, 只看有分的行)时整组退出蒸馏——
        同标签对也不收, 该组只剩逐条项; 0.001 = 一个量化量子 = 论文严格口径(并列不触发);
        纯组无正负可比、一侧全缺分的组无法判定, 均不受门影响。论文里构组前的 τ_neg 数据侧筛(式 7)已保证保留负例与正例间隔 > 1, 门恒不
        触发; 这里作为代码侧对照臂补上, 监控项报被门跳过的混合组占比。
        缺教师分的序列不进任何对。单边铰链只约束先后与最小间隔, 不回归教师的绝对分。
        评估 / 测试流可以没有教师分流(dataset 侧只对训练流强制要求): 这种 split 的批不带
        teacher_scores, 教师项按 0 计、不报教师指标; 训练批不带教师分则报错。
        """
        args = get_args()
        temperature = args.reranker_temperature
        loss_type = args.reranker_loss_type
        full_vocab = pointwise_form(args) == 'full_vocab'
        lform = listwise_form(args)

        if full_vocab:
            # output_tensor: [b, V/tp] 每行最后有效位置的全词表 logits(本 TP rank 的词表分片);
            # yes / no 两列 -> [b, 2](TP 下对 TP 组 all_reduce 求和), 与默认形态的分数同定义
            if output_tensor.dim() != 2 or output_tensor.shape[0] != last_pos_mask.shape[0]:
                raise ValueError(
                    f'--reranker-pointwise-form full_vocab expects the output [rows, vocab_shard] '
                    f'({last_pos_mask.shape[0]}, V/tp), got {tuple(output_tensor.shape)}')
            token_logits = yes_no_from_vocab_shard(output_tensor).float()
        else:
            # [b, s, 2] -> 每行最后有效位置的 yes/no logit: [b, 2]
            # CP>1 时 last_pos_mask 只在持有该位置的 rank 上为 1, all_reduce(sum) 还原全局值
            token_logits = (last_pos_mask.unsqueeze(-1).float() * output_tensor.float()).sum(dim=1)
            if args.context_parallel_size > 1:
                torch.distributed.all_reduce(token_logits,
                                             group=mpu.get_context_parallel_group())

        scores = token_logits[:, 0] - token_logits[:, 1]  # logit(yes) - logit(no), [b]
        if int(group_sizes.sum()) != scores.shape[0]:
            raise ValueError(
                f'group_sizes sum {int(group_sizes.sum())} != batch rows {scores.shape[0]}; '
                f'data pipeline mismatch (collator vs dataset)')

        if row_labels is None:
            # 旧格式: 组内首行(正样本) label=1, 其余 0 —— swift PointwiseRerankerLoss 的口径
            labels = torch.zeros_like(scores)
            starts = torch.cumsum(group_sizes, 0) - group_sizes
            labels[starts.long()] = 1
        else:
            labels = row_labels.to(device=scores.device).float()
            if labels.shape != scores.shape:
                raise ValueError(f'labels {tuple(labels.shape)} != batch rows {tuple(scores.shape)}')
            if int((labels != 0).sum() + (labels != 1).sum()) != labels.numel():
                raise ValueError('per-sequence labels must be 0/1')

        ce_full = None   # full_vocab: 每行的全词表词元交叉熵 [b]
        if full_vocab:
            positive_id, negative_id = resolve_reranker_token_ids()
            target = torch.full(labels.shape, negative_id, dtype=torch.long, device=labels.device)
            target[labels > 0.5] = positive_id
            # 逐行 loss [b]。vocab_parallel_cross_entropy 内部先 .float() 再就地改写传给它的 logits
            # (与 GPTModel 原生 loss 的用法相同): bf16 输入会被拷贝, 已是 fp32 的输入(模型输出被
            # Float16Module 转过, 或 fp32 训练)就被改写本身, 所以 fp32 时先 clone 一份。
            shard = output_tensor.unsqueeze(0)
            ce_full = vocab_parallel_cross_entropy(shard if shard.dtype != torch.float32 else shard.clone(),
                                                   target.unsqueeze(0)).squeeze(0)

        sizes = [int(k) for k in group_sizes.tolist()]
        labels_l = [float(v) for v in labels.tolist()]
        margin = args.reranker_margin
        w_pw = args.reranker_pointwise_weight
        w_rank = args.reranker_rank_weight
        w_teacher = getattr(args, 'reranker_teacher_weight', 0.0)
        # 评估 / 测试流可以没有教师分流(dataset 侧只对训练流强制要求), 这种 split 的批不带
        # teacher_scores, 教师项按 0 计; 训练批不带则是数据没按 --emit-teacher-scores 预处理, 报错
        # (megatron evaluate() 整段在 torch.no_grad() 下, 训练前向时梯度开启)
        if w_teacher > 0 and teacher_scores is None and torch.is_grad_enabled():
            raise ValueError('--reranker-teacher-weight > 0 but the training batch carries no '
                             'teacher_scores; re-preprocess with --emit-labels '
                             '--emit-teacher-scores')
        t_on_batch = w_teacher > 0 and teacher_scores is not None
        # E_g 组级门(式 11, 默认关): 只在教师项开着时才有意义
        t_gate_m = float(getattr(args, 'reranker_teacher_group_gate', 0.0) or 0.0)
        t_gate = t_on_batch and t_gate_m > 0.0
        # 门限换算到量化整数刻度(与 cap 同刻度): 0.001 = 一个量子 = 论文式 11 的严格大于
        t_gate_q = int(round(t_gate_m * TEACHER_SCORE_SCALE))
        if t_on_batch:
            if teacher_scores.shape != scores.shape:
                raise ValueError(f'teacher_scores {tuple(teacher_scores.shape)} != batch rows '
                                 f'{tuple(scores.shape)}')
            t_q = teacher_scores.to(device=scores.device).long().tolist()   # int32 量化分
            # 旧别名 pure / all 仍可用
            t_scope = {'pure': 'pure_groups', 'all': 'all_groups'}.get(
                args.reranker_teacher_pairs, args.reranker_teacher_pairs)
            t_with_pos_neg = (t_scope == 'all_groups_plus_pos_neg')
            t_eps = args.reranker_teacher_eps
            t_cap = args.reranker_teacher_margin_cap

        pw_terms = []      # 每组: 组内逐条 BCE 均值
        rank_terms = []    # 每个混合组: 度量项
        active_terms = []  # 每个混合组: 铰链是否激活(度量项 > 0), 仅监控
        # 教师对(逐 micro-batch 汇总, 向量化): 高 / 低分网页的行号、间隔 min(|δ|, cap)、所在组
        pair_hi: List[int] = []
        pair_lo: List[int] = []
        pair_m: List[float] = []
        pair_g: List[int] = []
        hits = 0.0
        teacher_hits = 0.0      # 教师对里铰链激活的对数(仅监控)
        n_teacher_pairs = 0
        n_mixed = 0
        n_gated = 0       # E_g 组级门跳过的混合组数(仅监控)
        binary_hits = 0.0
        binary_count = 0.0
        start = 0
        for gi, k in enumerate(sizes):
            r0 = start
            s_g = scores[r0:r0 + k]
            y_g = labels[r0:r0 + k]
            pos = [i for i in range(k) if labels_l[r0 + i] == 1.0]
            neg = [i for i in range(k) if labels_l[r0 + i] == 0.0]
            start += k
            if loss_type != 'listwise':
                if full_vocab:
                    # 全词表词元交叉熵: 组内逐行均值(与 yes_no 形态同样的组等权)
                    pw_terms.append(ce_full[r0:r0 + k].mean())
                else:
                    pw_terms.append(F.binary_cross_entropy_with_logits(s_g, y_g))
                with torch.no_grad():
                    binary_hits += float(((s_g > 0) == (y_g > 0.5)).sum())
                    binary_count += float(k)
            gated = False
            if t_gate and pos and neg:
                # E_g 组级门: max 比较在量化整数刻度上与原始分同次序, 不必除回刻度;
                # 触发条件 = 最高负例分至少超出最高正例分 t_gate_m(教师分单位, 与 cap / eps
                # 同刻度)。0.001 = 一个量子 = 论文式 11 的严格口径, 并列不触发
                t_p_max = t_n_max = None
                for i in pos:
                    t_v = t_q[r0 + i]
                    if t_v != TEACHER_SCORE_MISSING and (t_p_max is None or t_v > t_p_max):
                        t_p_max = t_v
                for i in neg:
                    t_v = t_q[r0 + i]
                    if t_v != TEACHER_SCORE_MISSING and (t_n_max is None or t_v > t_n_max):
                        t_n_max = t_v
                if t_p_max is not None and t_n_max is not None and t_n_max >= t_p_max + t_gate_q:
                    gated = True
                    n_gated += 1
            if t_on_batch and not gated and (t_scope != 'pure_groups' or not pos or not neg):
                for a in range(k):
                    t_a = t_q[r0 + a]
                    if t_a == TEACHER_SCORE_MISSING:
                        continue
                    for b in range(a + 1, k):
                        t_b = t_q[r0 + b]
                        if t_b == TEACHER_SCORE_MISSING:
                            continue
                        delta = (t_b - t_a) / TEACHER_SCORE_SCALE
                        if (labels_l[r0 + a] > 0.5) == (labels_l[r0 + b] > 0.5):
                            # 同标签对: 教师分高的网页为高分网页; |δ| <= eps 视为教师无次序
                            if abs(delta) <= t_eps:
                                continue
                            h_row, l_row = (b, a) if delta > 0 else (a, b)
                            pair_m.append(min(abs(delta), t_cap))
                        elif t_with_pos_neg:
                            # 正–负对: 只收教师与标签同向的(δ = t_正 − t_负 > eps)
                            a_is_pos = labels_l[r0 + a] > 0.5
                            delta_pn = -delta if a_is_pos else delta
                            if delta_pn <= t_eps:
                                continue
                            h_row, l_row = (a, b) if a_is_pos else (b, a)
                            pair_m.append(min(delta_pn, t_cap))
                        else:
                            continue    # 正负之间的次序由标签项负责
                        pair_hi.append(r0 + h_row)
                        pair_lo.append(r0 + l_row)
                        pair_g.append(gi)
            if not pos or not neg:
                continue    # 纯组: 只有逐条项(+ 教师项)
            n_mixed += 1
            s_p = s_g[pos]
            s_n = s_g[neg]
            if loss_type == 'listwise':
                if lform == 'ms_swift':
                    # ms-swift ListwiseRerankerLoss 的精确移植(89215ec0 的公式): 在每个正例处
                    # 拆组, 子组 = [该正例, 下一个正例), 最后一个正例到组尾; 长度 < 2 的子组跳过
                    # (ms-swift 的 min group size 默认 2), 每个子组一次 softmax CE(目标 = 子组
                    # 0 号 = 该正例), 组内对子组平均。正例在前时前面的正例都是 1 行子组、被跳过,
                    # 最后一个正例对后面的全部负例算 CE; 混合组恒有 >= 1 个 >= 2 行的子组。
                    sub = []
                    for jj, p0 in enumerate(pos):
                        end = pos[jj + 1] if jj + 1 < len(pos) else k
                        if end - p0 < 2:
                            continue
                        sub.append(F.cross_entropy((s_g[p0:end] / temperature).unsqueeze(0),
                                                   torch.zeros(1, dtype=torch.long, device=s_g.device)))
                    if not sub:
                        raise ValueError('internal: mixed group produced no ms_swift listwise subgroup')
                    rank_terms.append(torch.stack(sub).mean())
                else:
                    # 多正例推广(b5250a28): -log(正例位置的 softmax 概率之和); 单正例时 = 组内 CE(目标 0)
                    log_probs = F.log_softmax(s_g / temperature, dim=0)
                    rank_terms.append(-torch.logsumexp(log_probs[pos], dim=0))
            elif loss_type == 'pointwise':
                pass
            elif loss_type == 'pointwise_batchhard':
                # batch-hard 铰链: 组内最强负例 vs 最弱正例, 分差不足 margin 才有梯度
                rank_terms.append(F.relu(margin + s_n.max() - s_p.min()))
            else:  # pointwise_softplus
                # 软 batch-hard: 组内全部正负对各算一次 softplus(m - (s_p - s_n)) 再平均
                diff = s_p.unsqueeze(1) - s_n.unsqueeze(0)          # [|P|, |N|]
                rank_terms.append(F.softplus(margin - diff).mean())
            with torch.no_grad():
                if loss_type in ('pointwise_batchhard', 'pointwise_softplus'):
                    active_terms.append(float(rank_terms[-1] > 0))
                hits += float(int(s_g.argmax().item()) in pos)

        zero = scores.sum() * 0.0
        # 教师项(逐条类与列表式通用): 组内对均值 -> 组等权(没有教师对的组记 0, 仍计入组数)
        teacher_mean = zero
        if pair_hi:
            dev = scores.device
            hi_t = torch.tensor(pair_hi, dtype=torch.long, device=dev)
            lo_t = torch.tensor(pair_lo, dtype=torch.long, device=dev)
            m_t = torch.tensor(pair_m, dtype=scores.dtype, device=dev)
            g_t = torch.tensor(pair_g, dtype=torch.long, device=dev)
            hinge = F.relu(m_t - (scores[hi_t] - scores[lo_t]))             # [P]
            g_sum = torch.zeros(len(sizes), dtype=scores.dtype, device=dev)
            g_cnt = torch.zeros(len(sizes), dtype=scores.dtype, device=dev)
            g_sum = g_sum.index_add(0, g_t, hinge)
            g_cnt = g_cnt.index_add(0, g_t, torch.ones_like(hinge))
            teacher_mean = (g_sum / g_cnt.clamp(min=1.0)).sum() / len(sizes)
            n_teacher_pairs = len(pair_hi)
            with torch.no_grad():
                teacher_hits = float((hinge > 0).sum())
        if loss_type == 'listwise':
            # 列表式只作用混合组(纯组给不出组内 softmax 目标), 纯组的梯度来自教师项 ——
            # scope pure_groups 恰好只覆盖纯组。教师项开着时全纯且无可用教师对的 micro-batch
            # 是合法空转(组内全部 |δ| <= eps, loss = 0、零梯度, 教师对数指标里可见), 不报错;
            # 只有没开教师的真空转才是配置错误。评测态(no_grad)同样不报。
            if not rank_terms and not pair_hi and not t_on_batch and torch.is_grad_enabled():
                raise ValueError('listwise loss needs at least one mixed group per micro-batch '
                                 '(or the teacher term on the pure groups)')
            loss = (torch.stack(rank_terms).mean() if rank_terms else zero) \
                + w_teacher * teacher_mean
        else:
            # 逐条项: 组等权(每组先取组内均值); micro-batch = 1 组时与逐条等权完全一致
            pw_mean = torch.stack(pw_terms).mean() if pw_terms else zero
            rank_mean = torch.stack(rank_terms).mean() if rank_terms else zero
            loss = w_pw * pw_mean + w_rank * rank_mean + w_teacher * teacher_mean

        # acc 两种 loss 同口径: 组内 argmax 落在正例位置(组等权, 只数混合组) —— ms-swift
        # RerankerMetrics 与 Qwen3-Reranker 部署形态均为连续分数排序(MRR/NDCG),
        # 无绝对阈值; 温度除法不改变 argmax
        averaged_loss = average_losses_across_data_parallel_group([loss])
        acc_stat = torch.tensor([hits, float(n_mixed)], dtype=torch.float, device=scores.device)
        torch.distributed.all_reduce(acc_stat, group=mpu.get_data_parallel_group())
        metrics = {'reranker loss': averaged_loss[0],
                   'reranker acc': (acc_stat[0], acc_stat[1])}
        if loss_type != 'listwise':
            binary_stat = torch.tensor([binary_hits, binary_count], dtype=torch.float,
                                       device=scores.device)
            torch.distributed.all_reduce(binary_stat, group=mpu.get_data_parallel_group())
            metrics['reranker acc binary'] = (binary_stat[0], binary_stat[1])
        # 比例 / 每组对数类指标用 (分子, 分母) 二元组: megatron 对各 micro-batch 的二元组先分别
        # 求和再相除; 标量指标则是逐 micro-batch 取平均 —— micro-batch = 1 组时, 没有对的那
        # 一组会把"激活比例"稀释成 0, 所以不能报标量
        cnt_stat = torch.tensor([float(sum(active_terms)), teacher_hits, float(n_teacher_pairs),
                                 float(len(sizes)), float(n_gated)], dtype=torch.float,
                                device=scores.device)
        torch.distributed.all_reduce(cnt_stat, group=mpu.get_data_parallel_group())
        if loss_type in ('pointwise_batchhard', 'pointwise_softplus'):
            # 监控项: 逐条项 / 度量项 / 铰链激活的混合组占比
            rank_avg = average_losses_across_data_parallel_group([rank_mean])[0]
            pw_avg = average_losses_across_data_parallel_group([pw_mean])[0]
            metrics['reranker pointwise loss'] = pw_avg
            metrics['reranker rank loss'] = rank_avg
            metrics['reranker rank active'] = (cnt_stat[0], acc_stat[1])
        if full_vocab:
            # 监控项(full_vocab): reranker two way loss = 同批数据按 yes_no 形态会得到的逐条项
            # (组等权); reranker yesno mass = 逐行 c = p(yes) + p(no) 的均值(二元组 = 逐行求和
            # 后相除)。逐行恒有 c = exp(L_yes_no − L_full), 所以这两个量与 reranker loss 可以
            # 逐步对账: full_vocab 的逐条项均值 >= two way loss。
            with torch.no_grad():
                two_rows = F.binary_cross_entropy_with_logits(scores, labels, reduction='none')
                mass_rows = torch.exp(two_rows - ce_full.detach())
            starts = (torch.cumsum(group_sizes, 0) - group_sizes).tolist()
            two_mean = torch.stack([two_rows[s_:s_ + k].mean() for s_, k in zip(starts, sizes)]).mean()
            mass_stat = torch.stack([mass_rows.sum(), torch.full_like(mass_rows.sum(), scores.shape[0])])
            torch.distributed.all_reduce(mass_stat, group=mpu.get_data_parallel_group())
            metrics['reranker two way loss'] = average_losses_across_data_parallel_group([two_mean])[0]
            metrics['reranker yesno mass'] = (mass_stat[0], mass_stat[1])
        if t_on_batch:
            # 监控项: 教师项 / 教师对里铰链仍激活的比例 / 每组教师对数(读流核对项)
            # (逐条类与列表式都报; reranker loss 在两种形态下都含教师项)
            metrics['reranker teacher loss'] = average_losses_across_data_parallel_group(
                [teacher_mean])[0]
            metrics['reranker teacher active'] = (cnt_stat[1], cnt_stat[2])
            metrics['reranker teacher pairs'] = (cnt_stat[2], cnt_stat[3])
            if t_gate:
                # 监控项(E_g 组级门): 被整组退出蒸馏的混合组数 / 混合组数
                metrics['reranker teacher gated'] = (cnt_stat[4], acc_stat[1])
        return loss, metrics

    def forward_step(self, data_iterator, model):
        args = get_args()
        timers = get_timers()

        timers('batch-generator', log_level=2).start()
        tokens, last_pos_mask, group_sizes, attention_mask, _, row_labels, teacher_scores = \
            self.get_batch(data_iterator)
        timers('batch-generator').stop()

        if pointwise_form(args) == 'full_vocab':
            # 全词表形态: 模型只对每行最后一个有效位置算全词表 logits, 用 last_pos_mask 选位置
            output_tensor = model(tokens, None, attention_mask, last_pos_mask=last_pos_mask)
        else:
            output_tensor = model(tokens, None, attention_mask)

        return output_tensor, partial(self.loss_func, last_pos_mask, group_sizes, row_labels,
                                      teacher_scores)
