# Copyright (c) 2026. All rights reserved.
"""
参数冻结工具 (zhanghengheng/moe_exp 分支)。

用途: 嵌套MoE实验中只训练 router(+norm) 等轻量参数, 冻结全部专家与backbone。
原理: 在 model_provider 返回前(即 megatron get_model 的 DDP/Float16Module 包装之前)
      设置 requires_grad —— vendored megatron 的 DDP 与 optimizer 均会跳过
      requires_grad=False 的参数, 因此梯度缓冲/分布式优化器自动只覆盖可训参数。

命名基于 mcore (非HF): router = `*.mlp.router.weight` / `*.mlp.router.e_score_correction_bias`,
experts = `*.mlp.experts.*`(grouped-gemm 为 mlp.experts.weight1/2), shared = `*.mlp.shared_experts.*`,
norm = `*input_layernorm* / *pre_mlp_layernorm* / *q_layernorm* / *k_layernorm* / *final_norm*`。

CLI:
  --trainable-regex <regex>  (可重复) 白名单: 只有匹配的参数可训练
  --frozen-regex   <regex>  (可重复) 黑名单: 匹配的参数冻结(优先于白名单)
  --train-router-and-norm-only  预设: trainable = [r'\.mlp\.router\.', r'norm']
"""
import re

PRESET_ROUTER_NORM = (r'\.mlp\.router\.', r'norm')


def apply_param_freeze(model, args=None):
    """按 args 中的正则设置 requires_grad; 无任何冻结配置时原样返回。"""
    if args is None:
        from megatron.training import get_args
        args = get_args()
    trainable = list(getattr(args, 'trainable_regex', None) or [])
    if getattr(args, 'train_router_and_norm_only', False):
        trainable = list(PRESET_ROUTER_NORM) + trainable
    frozen = list(getattr(args, 'frozen_regex', None) or [])
    if not trainable and not frozen:
        return model

    tr = [re.compile(p) for p in trainable]
    fr = [re.compile(p) for p in frozen]
    n_train_params = n_total_params = 0
    n_train_tensors = 0
    train_names = []
    for name, p in model.named_parameters():
        n_total_params += p.numel()
        keep = any(r.search(name) for r in tr) if tr else True
        drop = any(r.search(name) for r in fr)
        p.requires_grad = keep and not drop
        if p.requires_grad:
            n_train_params += p.numel()
            n_train_tensors += 1
            train_names.append(name)

    try:
        from megatron.training import print_rank_0
    except ImportError:
        def print_rank_0(msg):
            print(msg, flush=True)
    pct = 100.0 * n_train_params / max(n_total_params, 1)
    print_rank_0(
        f"[param_freeze] trainable {n_train_tensors} tensors, "
        f"{n_train_params}/{n_total_params} params ({pct:.4f}%) | "
        f"trainable-regex={trainable} frozen-regex={frozen}"
    )
    for n in train_names[:20]:
        print_rank_0(f"[param_freeze]   + {n}")
    if len(train_names) > 20:
        print_rank_0(f"[param_freeze]   ... and {len(train_names) - 20} more")
    return model
