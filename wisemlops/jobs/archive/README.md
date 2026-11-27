# archive：作废 / 过时实验脚本（11-13 梳理归档）

归档原则：基线已废、口径被取代、或一次性探针结论已落档（RESULTS.md /
THROUGHPUT.md）的脚本。现行脚本只留 `webstudio_maxmbs_ab.sh`（吞吐爬梯）与
`webstudio_s1v2_lr_muon_matrix.sh`（质量侧），外加 qwen3_0_6b / ailab_slm_v2 的
SFT / reranker / MTP 作业流（非结构实验，未废）。

## A. mhc / mhclite 作废基线（s2-baseline-mistake-mhc）

s2 基线应为用户手写的 base `ailab_slm_0_5b_pretrain.yaml`（565.24M）；以下脚本
建在 mhclite / mhc 骨架上（enable_mhc=true, hc_mult=4），11-12 基线重置后全部
作废。MHC 口径吞吐已单独汇总于 structure/runs/THROUGHPUT.md「MHC-LITE 口径」节。

- `webstudio_pretrain_ailab_slm_mhc_0_5b.sh` — 早期全量 MHC pretrain
- `mtp_pretrain_ailab_slm_mhc_0_5b.sh` — 同上的 MTP 变体
- `webstudio_pretrain_ailab_slm_mhclite_0_5b.sh` — mhclite pretrain 主线
- `webstudio_pretrain_ailab_slm_mhclite_tier1.sh` — mhclite tier1 消融
- `webstudio_pretrain_ailab_slm_mhclite_tier1_nativepost.sh` — native post 变体
- `webstudio_pretrain_ailab_slm_mhclite_finalstack.sh` — finalstack 变体
- `webstudio_longseq_a056_ab.sh` — s2 a0 长序列（mhclite 骨架 AS-IS；MHC 口径
  吞吐的来源脚本，目录 runs/longseq*a056*）
- `webstudio_longseq_bcd056_ab.sh` — s2 b/c/d 长序列（mhclite 骨架；d1 用了
  错推导 conv-ffn=5120≠正解 4435；b1 显式 enable-mhc=false——b1 从未开 MHC）

## B. s1 时代长序列脚本（口径被爬梯协议取代）

以下为 s1(0.28B, d1_14l) 时代的定点/方案矩阵脚本，11-12 起 4 卡吞吐一律走
`webstudio_maxmbs_ab.sh` 的 r1 爬梯至 OOM 协议（用户钦定），定点口径作废。

- `webstudio_longseq_a0_ab.sh` — s1 a0（14×f pattern，14L 骨架）
- `webstudio_longseq32k_schemes.sh` — 32K 切分方案矩阵（convhalo/halo/ring/swahalo/uly）
- `webstudio_longseq32k_cp4_ulysses.sh` / `webstudio_longseq32k_dp4_sm4.sh` —
  s 层核切换后复测
- `webstudio_longseq64k_ab.sh` / `webstudio_longseq64k_dp4_probe.sh` /
  `webstudio_longseq64k_dp4_recompute_probe.sh` — 64K 三切分两轮对比与探针
- `webstudio_longseq128k_ab.sh` — 128K 四卡天花板 + GQA 头数消融

## C. 一次性探针（结论已定并落档）

- `webstudio_attrib_iter1_diff.sh` — iter1 A/B 恒定差归因（E 系列；argv 假说
  E5 证伪，终案=环境瞬态+算子非确定，见 memory loss-align-root-cause）
- `webstudio_swa_sm4_ab.sh` — s 层 [S,S] band mask 核切换 A/B（sm4 胜出）
- `webstudio_cp4_ulysses_ab.sh` — T-CP1 cp4 基线 vs dp4 锚（结论入 THROUGHPUT）
- `webstudio_tp4sp_ab.sh` — T-TP1 TP4+SP 冒烟与吞吐（结论入 THROUGHPUT）
- `webstudio_smoke_align_structure_s1v2_d1t.sh` — wisemlops launch 路径与原实验
  脚本的对齐冒烟（已对齐，使命完成）
