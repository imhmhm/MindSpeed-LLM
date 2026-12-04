"""Preprocess generative-reranker JSONL into a group-structured indexed dataset.

搜索团队数据样例：
{
    "channel": "default",
    "messages": [{"role": "user", "content": "你是一个严苛且精准的搜索相关性判定专家。能通过相关性、权威与可靠性、时效敏感性判断Document对回答或理解Query是否有实质性帮助。\n\n## Query: \n帮我生成一张沈阳局高铁形式照片\n[当前时间]：2025年11月12日\n[query分类]：铁路运输|交通摄影|高速铁路|城市\n[时效性]：弱时效性意图\n\n## Document: \n{doc_message}\n\n## 输出\n禁止任何解释！只允许输出yes或no。"}],
    "positive_messages": [
        [{"role": "assistant", "content": "[标题]：沈佳高铁沈白段全线铺轨完成-图片信息-沈阳市交通运输局\n[标题语义匹配度]：低\n[标题字面匹配度]：中\n[站点名]：jtj.shenyang.gov.cn 沈阳市交通运输局\n[站点分类]：交通\n[页面属性]：索引页\n[页面分类]：铁路建设|高铁|交通运输|基础设施建设|区域经济发展\n[来源]：普通网页\n[发布时间]：2025年05月08日\n[发布时间距离当前日期的天数]：180\n[内容]：5月4日，随着最后一对长钢轨在东山隧道内稳稳落下，与已铺轨道精准对接，标志着沈佳高铁沈白段（简称“沈白高铁”）全线铺轨施工圆满收尾，为全线开通奠定了坚实基础。沈白高铁正线全长430公里，设计时速350公里，正线起自沈阳北站，经辽宁省沈阳市、抚顺市、通化市、白山市、延边朝鲜族自治州等7个地市（州），终至长白山站。全线铺轨完成后，沈白高铁项目将加速推进无缝焊轨和轨道精调等工作，为联调联试和试运行做好准备。"}]
    ],
    "negative_messages": [
        [{"role": "assistant", "content": "[标题]：高铁乘务员手绘沈阳打卡地图送游客_腾讯新闻\n[标题语义匹配度]：中\n[标题字面匹配度]：低\n[站点名]：news.qq.com 腾讯网\n[站点分类]：新闻\n[页面属性]：新闻页\n[页面分类]：旅游|铁路|乘务员|文化传播|地方文化|旅游攻略\n[来源]：普通网页\n[发布时间]：2024年04月02日\n[发布时间距离当前日期的天数]：580\n[内容]：图为沈阳南至北京朝阳G976次列车乘务员霍宣洁(左)为乘车旅客发放手绘沈阳打卡地图。中新网记者 于海洋 摄图为沈阳南至北京朝阳G976次列车乘务员霍宣洁(左)为旅客讲解沈阳文化旅游图册。中新网记者 于海洋 摄图为沈阳南至北京朝阳G976次列车乘务员霍宣洁展示手绘沈阳打卡地图，为家乡代言。中新网记者 于海洋 摄图为沈阳南至北京朝阳G976次列车二组列车长谭莉敏(右)为乘务员霍宣洁的手绘沈阳打卡地图提出意见建议。中新网记者 于海洋 摄"}],
        [...]
    ]
}

磁盘格式(每条流, 一个 document = 一个 query 组, 组边界在 .idx 的 document_indices):
    默认:            {output_prefix}_packed_input_ids_document.bin/.idx
                     每组 1 正 + 1~max-negatives 负, 首条为正样本(训练侧按"首行 = 正"定标签)
    --emit-labels:   另写 {output_prefix}_packed_labels_document.bin/.idx, 每条序列 1 个
                     int32(1 正 / 0 负), 与 input_ids 同 document 边界; 组内全部网页保留
                     (正例在前), 允许全正 / 全负 / 单网页组, 供 pointwise + 度量损失使用
    --emit-teacher-scores(需 --emit-labels): 再写 {output_prefix}_packed_teacher_scores_document
                     .bin/.idx, 每条序列 1 个 int32 = round(1000 x 教师分 t), t 为教师的
                     logit(yes) − logit(no)(相对监督只用分差, 不用绝对值); 没有教师分的网页写
                     TEACHER_SCORE_MISSING(int32 最小值)。教师分来自记录里的 positive_scores /
                     negative_scores(与 positive_messages / negative_messages 等长的数值列表,
                     缺分填 null; 正文为空、被转换器丢掉的网页连同它的分一起丢), 或
                     --teacher-scores-file 指定的行对齐 sidecar jsonl(每行
                     {"pos_scores": [...], "neg_scores": [...]}, 与输入 jsonl 逐行对应, 记录
                     自身带分时以记录为准)。builder 的 dtype 全局是 int32(base.DATA_DTYPE),
                     所以分数量化成 int32 存, 训练侧除回 1000; 量化常数 TEACHER_SCORE_SCALE /
                     TEACHER_SCORE_MISSING 必须与 gen_reranker_dataset.py 的一致。
"""
import argparse
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import orjson

sys.path.append(str(Path(__file__).absolute().parent.parent))

from mindspeed_llm.tasks.preprocess.data_format_llamafactory import get_model_template
from mindspeed_llm.training.tokenizer import build_tokenizer

from preprocess_data.convert_methods import InstructionDatasetAttr
from preprocess_data.convert_methods import DATASET_CONVERT_METHODS
from preprocess_data.convert_methods import _reranker_doc_text
from preprocess_data.base import (
    DATA_DTYPE,
    BasePartition,
    add_preprocess_common_args,
    add_posttrain_args,
    finalize_args,
)
from preprocess_data.utils import get_input_paths

## zhh: 教师分流({output_prefix}_packed_teacher_scores_document)的量化口径: 每条序列 1 个 int32 =
## round(TEACHER_SCORE_SCALE x t), t = 教师 logit(yes) − logit(no); 没有教师分写 TEACHER_SCORE_MISSING。
## 必须与 mindspeed_llm/tasks/posttrain/gen_reranker/gen_reranker_dataset.py 的同名常数一致
TEACHER_SCORE_SCALE = 1000.0
TEACHER_SCORE_MISSING = int(np.iinfo(np.int32).min)


def _raw_bytes(x):
    """bytes_processed 口径: jsonl 行的字节数(带 sidecar 时取组行本身, 不计 sidecar)。"""
    if isinstance(x, tuple):
        x = x[0]
    return len(x) if isinstance(x, bytes) else 0


def _aligned_teacher_scores(sample, column, score_key, n_kept):
    """记录里的 score_key(positive_scores / negative_scores) -> 与转换器保留下来的网页等长的分列表。

    分列表按记录里的原始消息列表(column, 如 positive_messages)对齐; 转换器
    (convert_methods.convert_reranker_to_intermediate)会丢掉正文为空的网页, 这些网页不训练,
    它们的分一并丢掉 —— 否则正文为空的网页会让分列表"看起来"比保留下来的网页长而误报错位。
    n_kept = 转换器保留下来的该极性网页数, 与这里按同一判空规则过滤后的长度不一致时报错。
    """
    messages = sample.get(column) if column else None
    texts = [_reranker_doc_text(g) for g in messages] if isinstance(messages, list) else []
    scores = _parse_teacher_scores(sample.get(score_key), len(texts), score_key)
    kept = [s for s, text in zip(scores, texts) if text]
    if len(kept) != n_kept:
        raise ValueError(
            f'{score_key}: {len(kept)} scores survive the empty-doc filter of the converter but '
            f'the converter kept {n_kept} docs; the score list must align with {column}')
    return kept


def _parse_teacher_scores(values, n, name):
    """记录里的 positive_scores / negative_scores -> 与网页列表等长(n)的 float | None 列表。

    None(整项缺失)= 整组都没有教师分(全写 MISSING); 长度不符 / 含非数值直接报错 —— 教师分
    错位不能靠静默丢记录来兜(会整份数据被丢光而不自知)。NaN / inf 当缺分。
    """
    if values is None:
        return [None] * n
    if not isinstance(values, list) or len(values) != n:
        raise ValueError(
            f'{name} must be a list aligned with the message list: expected {n} entries, got '
            f'{type(values).__name__} of length {len(values) if isinstance(values, list) else "-"}')
    out = []
    for i, v in enumerate(values):
        if v is None:
            out.append(None)
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f'{name}[{i}] is not a number or null: {type(v).__name__}')
        out.append(float(v) if math.isfinite(float(v)) else None)
    return out


def _quantize_teacher_score(t):
    q = int(round(t * TEACHER_SCORE_SCALE))
    if not (TEACHER_SCORE_MISSING < q <= np.iinfo(np.int32).max):
        raise ValueError(f'teacher score {t} out of the int32 x {TEACHER_SCORE_SCALE:g} range')
    return q


def get_args():
    parser = argparse.ArgumentParser()
    add_preprocess_common_args(parser)
    add_posttrain_args(parser)

    group = parser.add_argument_group(title='reranker')
    group.add_argument('--max-negatives', type=int, default=5,
                       help='Max negative docs sampled per record (= swift MAX_NEGATIVE_SAMPLES); '
                            'actual group size = 1 + min(available, this), variable')
    group.add_argument('--min-group-size', type=int, default=2,
                       help='Min sequences per group (= swift LISTWISE_RERANKER_MIN_GROUP_SIZE); '
                            'records with fewer are skipped')
    group.add_argument('--doc-placeholder', type=str, default='{doc_message}',
                       help='Placeholder in the query template, replaced by each doc text')
    group.add_argument('--positive-token', type=str, default='yes',
                       help='Label token filled for positive docs (must match '
                            '--reranker-positive-token on the training side)')
    group.add_argument('--negative-token', type=str, default='no',
                       help='Label token filled for negative docs (must match '
                            '--reranker-negative-token on the training side)')
    group.add_argument('--emit-labels', action='store_true',
                       help='Multi-positive / pure-group mode: keep every doc of the record '
                            '(positives first, then negatives; no sampling, no_positive '
                            'records are kept) and write a parallel per-sequence label '
                            'stream {output_prefix}_packed_labels_document (1 = positive, '
                            '0 = negative). --max-negatives is ignored; use '
                            '--min-group-size 1 to keep single-doc groups. The training '
                            'side reads the labels for pointwise / batch-hard / softplus '
                            'losses; without this flag the output is the legacy 1-pos '
                            'format (label = first row of each group).')
    group.add_argument('--emit-teacher-scores', action='store_true',
                       help='Teacher-score stream for relative supervision (needs '
                            '--emit-labels): write {output_prefix}_packed_teacher_scores_'
                            'document, 1 int32 per sequence = round(1000 x t), t = teacher '
                            'logit(yes) - logit(no); sequences without a teacher score are '
                            'written as the int32 minimum (missing). Scores come from '
                            'positive_scores / negative_scores in each record (lists aligned '
                            'with positive_messages / negative_messages, null = missing) '
                            'and/or --teacher-scores-file.')
    group.add_argument('--teacher-scores-file', type=str, default=None,
                       help='Row-aligned sidecar jsonl with teacher scores for the input '
                            'jsonl: one line per record, {"pos_scores": [...], '
                            '"neg_scores": [...]}. Implies --emit-teacher-scores; single '
                            'jsonl input only. A record that carries its own '
                            'positive_scores / negative_scores keeps them. A row-count '
                            'mismatch or a malformed sidecar line is an error (records are '
                            'never dropped silently).')

    args = parser.parse_args()
    return finalize_args(args)


class RerankerEncoder(object):
    """
    搜索团队reranker数据
    """

    def __init__(self, args):
        super().__init__()

        self.args = args
        self.llama_factory_template = get_model_template(
            args.prompt_type.strip(), args.prompt_type_path.strip(),
            enable_thinking=args.enable_thinking
        )

        self.max_negatives = args.max_negatives
        self.min_group_size = args.min_group_size
        self.doc_placeholder = args.doc_placeholder
        self.positive_token = args.positive_token
        self.negative_token = args.negative_token
        self.seq_length = args.seq_length
        self.emit_labels = getattr(args, 'emit_labels', False)
        self.emit_teacher_scores = getattr(args, 'emit_teacher_scores', False)

        self.dataset_attr = InstructionDatasetAttr("file", dataset_name="RerankerGroupHandler")
        self.dataset_attr.dataset_additional_keys = self.args.dataset_additional_keys
        self.dataset_attr.messages = "messages"
        ## --map-keys: {"messages": "", "positive": "", "negative": "", "system": "",}
        if args.map_keys is not None:
            for attr_name, column_name in args.map_keys.items():
                setattr(self.dataset_attr, attr_name, column_name)
        self.convert_dataset_to_intermediate = DATASET_CONVERT_METHODS[args.convert_method]

    def initializer(self):
        # Use Encoder class as a container for global data
        RerankerEncoder.tokenizer = build_tokenizer(self.args)
        RerankerEncoder.dtype = DATA_DTYPE

    def _encode_sample(self, query_tpl: str, doc_text: str, system, label) -> List[int]:
        """single sample -> prompt-only
        1) replace doc_placeholder with single positive/negative doc
        2) chat template; the assistant slot carries the doc's label token
           (positive/negative token)
        """
        content = query_tpl.replace(self.doc_placeholder, doc_text)
        hf_tokenizer = RerankerEncoder.tokenizer.tokenizer
        messages = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": label},
        ]
        prompt_ids, _ = self.llama_factory_template.encode_oneturn(hf_tokenizer, messages, system, None)
        return prompt_ids

    @staticmethod
    def _drop(reason, x=None):
        """丢弃记录的哨兵返回: 原因放 ids['_drop'](写盘循环只遍历 json_keys, 自动忽略);
        bytes_tokenized 填 1 以穿过 BasePartition 的 filter(x[-1] > 0) 到达统计侧。"""
        return {'_drop': reason}, {}, _raw_bytes(x), 1

    def encode(self, x):
        ## jsonl: bytes(可带行对齐的教师分 sidecar, 即 (组行, sidecar 行, 行号) 三元组), parquet: dict
        sidecar = None
        row_no = None
        if isinstance(x, tuple):
            x, sidecar, row_no = x
        if isinstance(x, bytes):
            try:
                sample = orjson.loads(x)
            except Exception:
                return self._drop('bad_line', x)
        else:
            sample = x
        if sidecar is not None:
            ## --teacher-scores-file: sidecar 的 pos_scores / neg_scores 并入记录(记录自带的优先)。
            ## sidecar 行坏了直接报错而不是丢记录: 教师分错位 / 残缺不能靠静默丢数据兜
            try:
                side = orjson.loads(sidecar)
            except Exception:
                raise ValueError(
                    f'--teacher-scores-file: the sidecar line for record {row_no} of the input is '
                    f'not valid JSON ({len(sidecar)} bytes); fix the sidecar instead of '
                    f'dropping records') from None
            if not isinstance(side, dict):
                raise ValueError(
                    f'--teacher-scores-file: the sidecar line for record {row_no} of the input is '
                    f'a JSON {type(side).__name__}, expected an object with pos_scores / neg_scores')
            for k_src, k_dst in (('pos_scores', 'positive_scores'),
                                 ('neg_scores', 'negative_scores')):
                if k_src in side and k_dst not in sample:
                    sample[k_dst] = side[k_src]

        ids = {}
        lens = {}

        converted = self.convert_dataset_to_intermediate(sample, self.dataset_attr)
        prompt_msgs = converted["prompt"]
        if not prompt_msgs:
            return self._drop('no_query', x)
        query_tpl = prompt_msgs[0].get('content') or ''
        if self.doc_placeholder not in query_tpl:
            return self._drop('no_placeholder', x)
        system = converted["system"][0] or None
        positives = converted["positive"]
        negatives = converted["negative"]

        if self.emit_labels:
            ## zhh: 多正例 / 全正 / 全负组模式(--emit-labels): 组内全部网页都保留(正例在前、
            ## 负例在后, 各自保持文件顺序), 不抽样、不丢弃 no_positive 记录; 逐序列标签
            ## (1 正 / 0 负)写入与 input_ids 同 document 边界的并列 labels 流; 超长网页逐条
            ## 丢弃(正例也一样), 剩余序列数不足 min-group-size 才整组丢弃
            if not positives and not negatives:
                return self._drop('no_docs', x)
            if self.emit_teacher_scores:
                ## 教师分: 记录里的 positive_scores / negative_scores(缺项 = 整组无分, 全写
                ## MISSING), 对齐记录里的原始消息列表, 再随转换器丢掉的空正文网页一并丢分
                doc_scores = (_aligned_teacher_scores(
                    sample, getattr(self.dataset_attr, 'positive'), 'positive_scores', len(positives))
                    + _aligned_teacher_scores(
                        sample, getattr(self.dataset_attr, 'negative'), 'negative_scores', len(negatives)))
            group_ids = []
            group_labels = []
            group_scores = []
            docs_dropped = 0
            all_docs = [(d, 1) for d in positives] + [(d, 0) for d in negatives]
            for di, (doc_text, label) in enumerate(all_docs):
                seq_ids = self._encode_sample(
                    query_tpl, doc_text, system,
                    self.positive_token if label else self.negative_token)
                if self.seq_length is not None and len(seq_ids) > self.seq_length:
                    docs_dropped += 1
                    continue
                group_ids.append(seq_ids)
                group_labels.append(label)
                if self.emit_teacher_scores:
                    ## di 是网页在记录里的下标(超长丢掉的网页其分一并丢掉, 流保持逐序列对齐)
                    t = doc_scores[di]
                    group_scores.append(TEACHER_SCORE_MISSING if t is None
                                        else _quantize_teacher_score(t))
            if len(group_ids) < self.min_group_size:
                return self._drop('group_small', x)
            ids['input_ids'] = np.concatenate(
                [np.asarray(seq, dtype=DATA_DTYPE) for seq in group_ids]).tobytes(order='C')
            lens['input_ids'] = [len(seq) for seq in group_ids]
            ids['labels'] = np.asarray(group_labels, dtype=DATA_DTYPE).tobytes(order='C')
            lens['labels'] = [1] * len(group_ids)
            if self.emit_teacher_scores:
                ids['teacher_scores'] = np.asarray(group_scores, dtype=DATA_DTYPE).tobytes(order='C')
                lens['teacher_scores'] = [1] * len(group_ids)
            lens['_docs_dropped'] = docs_dropped  # 额外键, 写盘循环只遍历 json_keys, 仅供统计
            bytes_tokenized = sum(lens['input_ids']) * DATA_DTYPE().itemsize
            bytes_processed = _raw_bytes(x)
            return ids, lens, bytes_processed, bytes_tokenized

        if not positives:
            return self._drop('no_positive', x)

        ## zhh: 搜索团队数据: 每组 1 正 + min(可用, max) 负, 组大小可变, 不足 min-group-size 跳过
        n_neg = min(len(negatives), self.max_negatives)
        if n_neg + 1 < self.min_group_size:
            return self._drop('few_negs', x)
        chosen_negs = list(negatives) if n_neg == len(negatives) else random.sample(negatives, n_neg)
        chosen_pos = positives[0] if len(positives) == 1 else random.choice(positives)

        pos_ids = self._encode_sample(query_tpl, chosen_pos, system, self.positive_token)
        if self.seq_length is not None and len(pos_ids) > self.seq_length:
            return self._drop('pos_overlen', x)

        group_ids = [pos_ids]
        n_neg_dropped = 0
        for doc_text in chosen_negs:
            seq_ids = self._encode_sample(query_tpl, doc_text, system, self.negative_token)
            if self.seq_length is not None and len(seq_ids) > self.seq_length:
                n_neg_dropped += 1
                continue
            group_ids.append(seq_ids)
        if len(group_ids) < self.min_group_size:
            return self._drop('group_small', x)

        ids['input_ids'] = np.concatenate(
            [np.asarray(seq, dtype=DATA_DTYPE) for seq in group_ids]).tobytes(order='C')
        lens['input_ids'] = [len(seq) for seq in group_ids]
        lens['_negs_dropped'] = n_neg_dropped  # 额外键, 写盘循环只遍历 json_keys, 仅供统计
        bytes_tokenized = sum(lens['input_ids']) * DATA_DTYPE().itemsize
        bytes_processed = _raw_bytes(x)
        return ids, lens, bytes_processed, bytes_tokenized


class RerankerPartition(BasePartition):

    PACKED_SUFFIX = "_packed"
    encoder_cls = RerankerEncoder

    def _jsonl_row_iter(self, fin, input_file_path):
        ## --teacher-scores-file: sidecar 与输入 jsonl 逐行配对后交给 encode(记录自带的分优先)。
        ## 行数不符(任一方向)直接报错: 教师分错位不能静默训练
        side_path = getattr(self.args, 'teacher_scores_file', None)
        if not side_path:
            return fin
        side = open(side_path, 'rb')

        def zipped():
            try:
                n = 0
                for line in fin:
                    s = side.readline()
                    if not s:
                        raise ValueError(f'--teacher-scores-file {side_path} has fewer rows than '
                                         f'{input_file_path} (ran out at row {n + 1})')
                    yield (line, s, n + 1)     # 行号从 1 起, 只用于报错定位
                    n += 1
                if side.readline():
                    raise ValueError(f'--teacher-scores-file {side_path} has more rows than '
                                     f'{input_file_path}')
            finally:
                side.close()
        return zipped()

    def _consume_encoded(self, encoded_docs, builders, proc_start):
        total_bytes_processed = 0
        total_bytes_tokenized = 0
        drop_counts = {}       # 记录级丢弃原因 -> 数量(哨兵经 ids['_drop'] 带回)
        negs_dropped = 0       # 序列级: 组内被长度过滤掉的负样本数(lens['_negs_dropped'])
        docs_dropped = 0       # 序列级(--emit-labels): 组内被长度过滤掉的网页数(正负都算)
        teacher_scored = 0     # 序列级(--emit-teacher-scores): 带教师分的序列数
        written = 0
        for doc, doc_len, bytes_processed, bytes_tokenized in encoded_docs:
            total_bytes_processed += bytes_processed
            total_bytes_tokenized += bytes_tokenized
            if '_drop' in doc:
                drop_counts[doc['_drop']] = drop_counts.get(doc['_drop'], 0) + 1
                continue
            negs_dropped += doc_len.get('_negs_dropped', 0)
            docs_dropped += doc_len.get('_docs_dropped', 0)
            if 'labels' in doc and len(doc_len['labels']) != len(doc_len['input_ids']):
                ## safety guard: labels 流必须与 input_ids 逐序列对齐(同 document 边界)
                drop_counts['guard_label_misaligned'] = drop_counts.get('guard_label_misaligned', 0) + 1
                continue
            if 'teacher_scores' in doc:
                if len(doc_len['teacher_scores']) != len(doc_len['input_ids']):
                    ## safety guard: 教师分流同样逐序列对齐
                    drop_counts['guard_teacher_misaligned'] = \
                        drop_counts.get('guard_teacher_misaligned', 0) + 1
                    continue
                teacher_scored += int((np.frombuffer(doc['teacher_scores'], dtype=DATA_DTYPE)
                                       != TEACHER_SCORE_MISSING).sum())
            ## safety guard: encode 侧已保证 <= seq_length, 此处若触发说明有 bug(整组丢弃,
            ## 保证各 json-key 流的 document 边界一致)
            if self.args.seq_length is not None and any(
                    max(doc_len[key]) > self.args.seq_length for key in self.args.json_keys):
                drop_counts['guard_overlen'] = drop_counts.get('guard_overlen', 0) + 1
                continue
            ## one document = one query group (multi-item), group boundary = document_indices
            for key in self.args.json_keys:
                builders[key].add_document_np_bytes(doc[key], doc_len[key])
            written += 1

            self.print_processing_stats(written, proc_start, total_bytes_processed, total_bytes_tokenized,
                                        log_interval=self.args.log_interval)

        total = written + sum(drop_counts.values())
        print(f"[reranker-preprocess] records: {total}, groups written: {written}, "
              f"dropped: {drop_counts or 0}, negatives dropped by length: {negs_dropped}"
              + (f", docs dropped by length (emit-labels): {docs_dropped}" if docs_dropped else "")
              + (f", sequences with teacher scores: {teacher_scored}"
                 if 'teacher_scores' in self.args.json_keys else ""),
              flush=True)


def main():
    args = get_args()
    if args.teacher_scores_file:
        ## sidecar 隐含开教师分流; 只支持单个 jsonl 输入(sidecar 与它逐行对齐)
        args.emit_teacher_scores = True
        input_paths = get_input_paths(args.input)
        if len(input_paths) != 1:
            raise ValueError(f'--teacher-scores-file needs exactly one input jsonl (row-aligned), '
                             f'got {len(input_paths)}: {args.input}')
        if input_paths[0].endswith(('.parquet', '.parq')):
            ## parquet 走 _parquet_row_iter, 不经过行配对: sidecar 会被静默忽略(整份数据全部缺分)
            raise ValueError(f'--teacher-scores-file needs a jsonl input (the sidecar is paired '
                             f'line by line), got parquet: {input_paths[0]}')
        if not os.path.isfile(args.teacher_scores_file):
            raise ValueError(f'--teacher-scores-file not found: {args.teacher_scores_file}')
    if args.emit_teacher_scores and not args.emit_labels:
        raise ValueError('--emit-teacher-scores needs --emit-labels (teacher supervision is '
                         'relative within a group; the per-sequence labels are still required)')
    args.json_keys = ['input_ids', 'labels'] if args.emit_labels else ['input_ids']
    if args.emit_teacher_scores:
        args.json_keys.append('teacher_scores')
    if args.seq_length is None:
        raise ValueError('--seq-length is required for reranker preprocessing')
    if not args.prompt_type:
        raise ValueError('--prompt-type is required (e.g. qwen3 / ailab_slm)')
    partition = RerankerPartition(args, args.workers)
    partition.run()


if __name__ == '__main__':
    main()
