# 0.56B 激活 MoE 的 20B 配对续训

在 WiseMLOps 选择本实验分支和训练镜像，每个作业跑一个结构。启动脚本沿用平台的 CANN/ATB 环境、预训练 YAML 和 wisemlops/launch.py。每节点运行同一条命令，平台注入 MA_NUM_HOSTS、VC_TASK_INDEX、MA_TASK_NAME、MA_VJ_NAME。每节点 8 张 910B，EP8、TP1、CP1、PP1。优先 4 节点，排期较早时用 2 节点；单机适用于启动验证。每个结构、每个输出目录同时只运行一项写作业。

```bash
ARM=d2 MODE=calibrate bash wisemlops/jobs/mtp_pretrain_ailab_slm_moe_20b.sh
ARM=d2 MODE=train bash wisemlops/jobs/mtp_pretrain_ailab_slm_moe_20b.sh
```

全 GQA 对照使用 ARM=full 重复上述两步。第一次从各自第 1716 步的模型、Adam 和 RNG 继续，两臂共享 seed 3668。校准沿用完整 20B 学习率日程，到 1836 步保存。在日志中排除启动后 20 步，取后 100 步的总位置数除以总训练秒数和总卡数，并核对有限 loss、梯度、无跳步及各 EP 分片。续训在同一目录自动接最新完整检查点。独立复核使用 MODE=score，打印原生末批验证并重新生成冻结面板。MODE=smoke 只走 1716→1717、存盘与冻结面板评分，输出在单独的 smoke 子目录。

| 设置 | 两臂共同设置或差异 |
|---|---|
| 模型 | 28 层，H1024，GQA 16:4、每头 128；64 专家选 2、专家中间维 2048。full 每层全注意力；d2 为 15 层 gated conv k7、7 层全注意力、6 层滑窗 W256。 |
| 优化 | Adam，GBS256、MBS2、4096 位置；8、16、32 卡的梯度累积为 16、8、4。保持原 19 步预热，峰值 3e-4，稳定至 17160 步，末 1914 步 cosine 至 3e-5。 |
| 数据 | 每步 1,048,576 个训练位置，19074 步合计 20,000,538,624。从已有 1,799,356,416 个位置继续，每臂新增 18,201,182,208。使用固定八路配比、子源索引和混合顺序；精确清单及 SHA 见同目录 moe_20b_inputs.json。 |
| 验证 | 每 1024 步和终点各 512 序列；承接原生验证游标。冻结八域各 32 个 4K 窗口，另有四域续写和 4K 内反事实检索。两臂需用相同集合。 |
| 卡时 | 由 8 卡 seed 3668 的 2B 作业估算，从 1716 起两臂顺序跑完约 25 小时（32 卡）或 47 小时（16 卡），排队和首次跨节点调试另计。实测校准后更新。 |

默认代码在 /opt/huawei/schedule-train/algorithm/MindSpeed-LLM，共享盘在 /opt/huawei/dataset/huashan_zhh_wulan_pfs。可用 MTP_CODE_DIR、MTP_DATASET_HOME、ML_DATA_HOME 指向相应挂载。语料前缀在 ML_DATA_HOME/ml_data__ailab_slm，默认 ML_DATA_HOME 为共享盘下的 ml_data。词表由标准 YAML 的模型路径加载。冻结窗口清单、迁移题清单及对应 npz 需挂载于共享盘的 looped_transformers/evaluation/2b_v1。启动时校验词表、语料文件大小与抽样字节、索引顺序、面板哈希。语料抽样指纹只覆盖各源文件四段；团队正式 100B manifest 的版本另行核对。

源检查点位于共享盘的 looped_transformers/checkpoints/local_2b/{arm}_3668。输出在 ckpt/mcore/ailab_slm_moe_20b/{arm}_3668 下的 checkpoints、indices 和 holdout_19074.json。每 1716 步持久化，包含 17160 步的稳定段；每个完整 EP8 检查点约 180 GB。两臂预留合计约 5 TB，另计 smoke 与平台日志。MOE_20B_ROOT 可改输出父目录。跨节点吞吐、重新分配 DP 后的路由和续训数值，须用实际分配的节点校准。
