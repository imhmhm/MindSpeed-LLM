# Structure Exp：小模型高效结构对比（0.3B dense，昇腾 910B）

在昇腾 910B（4 卡 DP）上对比 dense 小模型的 attention/序列混合结构，目标是找到
**计算效率（长序列吞吐）与模型质量（val loss / lm-eval）** 兼顾的结构。第一阶段
（s1）只做 dense、统一 24L/h1024/ffn2816 底座，只换"注意力家族"。

调研背景（LFM3/GDN/KDA/NSA-DSA/昇腾算子支持矩阵）见工作区
`structure/survey_attention_innovations_ascend910b.md`。

## s1 实验矩阵

| MODE | 结构 | 层排布 | 说明 |
|---|---|---|---|
| `a0` | dense GQA full attention | 24×attn | Qwen3 式 baseline（16Q/4KV，RoPE base 1e5，QK-norm） |
| `a1_swa` | a0 + 滑窗 1024 | 24×swa-attn | Ascend FA `sparse_mode=4` 路径 |
| `b1_gdn2to1` | GDN hybrid 2:1 | 16×GDN + 8×attn | Qwen3-Next 同款（conv1b k=4、L2norm、A gate、partial RoPE 0.25） |
| `b2_gdn6to1` | GDN hybrid 6:1 | 21×GDN + 3×attn | 更高线性占比（对齐 Kimi 3:1~7:1 区间上沿） |

统一配置：ailab_slm tokenizer（vocab 64512，untied embedding）、seq 4096、
MBS 6 × GBS 24（4×910B DP，98,304 tok/step）、AdamW(0.9,0.95) wd 0.1 clip 1.0、
lr 3e-4 cosine→3e-5、warmup 1024、bf16、seed 42；数据为生产线同款 8 前缀加权
blend（加权总量 ~101B tokens：dclm_top 1 / siye_zh 1 / stack_edu 1 / megamath
0.4+0.4 / exams 0.05+0.1+0.05），split 98,2,0（val loss 每 1000 步）。

参数量（iter_0020400 ckpt 逐键实测）：**a0/a1_swa 0.4027B，b1 0.4513B，b2 0.4605B**
（untied emb+head 132.1M；attn 层 12.06M vs GDN 层 13.92M，即 GDN 每层 +1.86M）。
命名沿用 GDN 论文的 "340M" 规格级（同 24L/h1024/ffn2816 但 tied embedding ≈0.336B），
本实验 untied + vocab64512 后实际 0.40-0.46B。注意 megatron 日志对 b 组少报
（打印 0.3965B，漏计 ~54.8M GDN 参数），以 ckpt 实测为准。b1 比 a0 多 12.1% 参数，
iso-param 对照（a0 加宽 ffn 或 25L）在 b 组胜出后补。

### 训练轮次

- 第一轮（筛选）：2.0B tokens（TRAIN_ITERS=20400），~7.2h/组，wulan 4 卡串行
- 第二轮（复验）：胜者 20B tokens 对齐 arXiv:2507.06457 的 GDN 论文预算——天级任务
  **走云上**：生成 `wisemlops/jobs/debug-pretrain_structure_<winner>_340m_20b.sh` +
  config yaml（仿 mtp demo 脚本），由用户启动

### 运行

```bash
cd $CODE_DIR
MODE=a0 bash experiments/structure/pretrain_340m.sh            # 其余环境变量见脚本头
```

评测：复用 `examples/mcore/gated_deltanet/evaluate_gated_deltanet_lmeval.sh`
（lm-eval：hellaswag/arc/piqa/lambada 等，直接读 mcore ckpt），A 组同理。
长序列吞吐 bench（8K/16K/32K/64K prefill+decode）脚本在本目录 `bench/` 下补充。

## 已知问题

1. **GDN 混合层 + torch_dist 保存必炸（已修复）**：混合布局下逐层权重在 dist-ckpt
   堆叠轴上有洞（dt_bias/A_log/in_proj_ba 只在 16/24 层、qkv 只在 8/24 层），
   `save_preprocess → validate_sharding_integrity` 在首个保存点抛
   `CheckpointingException`（实测 iter5000 崩溃，`--ckpt-assume-constant-structure`
   仅在 `--ckpt-fully-parallel-save` 且已有缓存策略时才关校验，绕不过）。
   **修复**：b 组（GDN hybrid）改用 `--ckpt-format torch`（legacy 逐层键，无堆叠
   校验，且 convert_ckpt_v2 直接可读）；a 组保持 torch_dist（无洞，正常保存）。
   彻底方案（给 GDN 模块按上游做法补 per-type `sharded_state_dict`）留作后续。
2. B 组沿用 qwen3-next 家族默认（partial RoPE 0.25 + base 1e4），A 组用现代标准
   （full RoPE + base 1e5）——家族级对比，非单一变量；RoPE 消融见调研文档
   （Kimi NoPE vs Qwen 保留 RoPE 结论相反）。
3. `--sliding-window` 在 `custom_dot_product_attention` 中全局改 `args.sparse_mode=4`，
   A1 为全层 SWA（非 interleave）；interleave 变体（`--interleave-sliding-window`）后置。
