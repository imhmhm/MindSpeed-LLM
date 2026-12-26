# 22.8M SWE-PreTrain 全量作业

## R3 云上 D2 系列，无 MTP

WiseMLOps 选择分支 `zhanghengheng/dev_26.1.0_swe_pretrain_22m`，统一启动文件为 `wisemlops/jobs/job_launcher_swe.sh`。在所有节点设置相同的 `JOB_REGION` 和 `JOB_INDEX`。同一地区切换实验只改编号，模型和训练日程由编号决定。

| 环境变量 | 12 层模型代号 | 全局层 | 优化器 | 读取格式 | 实验脚本 |
|---|---|---|---|---|---|
| `JOB_INDEX=1` | `D2-CCFS-CFCSx2` | 3、6、10 | AdamW | IndexedDataset | `debug-mtp_swe-1.sh` |
| `JOB_INDEX=2` | `D2-CSCFx3` | 4、8、12 | Muon + AdamW | IndexedDataset | `debug-mtp_swe-2.sh` |
| `JOB_INDEX=3` | `D2-CSCFx3` | 4、8、12 | Muon + AdamW，输入词表免衰减 | IndexedDataset | `debug-mtp_swe-3.sh` |
| `JOB_INDEX=4` | `D2-CSCFx3` | 4、8、12 | 同 Job 3，改用 CopyTikTok 32K | IndexedDataset | `debug-mtp_swe-4.sh` |
| `JOB_INDEX=5` | `D2-CSCFx3`，RoPE C | 4、8、12 | 同 Job 4 | IndexedDataset | `debug-mtp_swe-5.sh` |

C 代表短卷积，F 代表全局注意力，S 代表 256 窗口注意力。Job 2 取 [LFM3 官方配置](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/main/config.json) 的中段 CSCF，重复三次。历史 `D2-CFCSx3` 的全局层在 2、6、10。内部 `d2` 仍为模型家族标识。历史检查点缺少 `model_code` 时按 `ablation.pattern` 识别，缺少层序字段时按 `D2-CCFS-CFCSx2` 识别。

前三个编号使用同一份 IndexedDataset、相同的路径和训练入口。编号决定层序、优化器、峰值学习率和检查点目录。Job 2 在保持词表、数据顺序、首尾共享、无 MTP 和余弦日程形状的前提下，检验新组合的整体收益。两个长文件名仍指向原 AdamW 配方，旧 Packed 任务从 `mtp_pretrain_ailab_swe_22m_d2_tied_nomtp.sh` 恢复。新 Job 2 使用统一编号入口和独立检查点目录。

### FFN 宽度与其他参数的生效范围

Job 1～5 默认仍用 680。云上在同一作业设置 `SWE_FFN_HIDDEN_SIZE=672` 即可做宽度对照，或者直接在编号脚本中写 `ffn-hidden-size=672`。脚本最终传给 WiseMLOps 的 `ffn-hidden-size` 决定模型实际形状。WebStudio 入口 `webstudio_pretrain_ailab_swe_22m.sh` 可追加 `ffn-hidden-size=672`，手动实验请单独设置 `SWE_SAVE`。通用 YAML 的 576 是 Inkling 默认值，编号脚本会覆盖它。

- 预检查看 `flags.ffn-hidden-size`，启动后查看 `SWE model_code` 行的 `ffn_hidden_size`。训练配方、探针验收、终点验收和评分摘要记录实际宽度。D2 每层上投影形状为 `[2 × FFN, 512]`，下投影为 `[512, FFN]`。680 对应主干 22,798,592 个参数，672 对应 22,651,136 个参数。
- 云上非默认宽度在检查点目录名末尾加 `_ffn672` 等后缀，探针和正式训练共用该目录。默认宽度保持原目录。缺少宽度字段的历史配方按当时真实实现恢复，D2 为 680、Inkling 为 576。评分按训练配方重建，并校验 12 层实际权重形状。原作者的公开模型仍按其自身 `config.json` 构建。
- 对比时固定同一机器、层序、数据、起点与批量。若独立重跑同一宽度，使用新的 `SWE_RUN_ID`。

| 选项 | 目前实际行为 |
|---|---|
| `num-layers`、`hidden-size`、`num-attention-heads`、`num-query-groups`、`kv-channels`、`group-query-attention` | 自定义 22M 主干固定 12 层、512、8 个 Q 头、2 个 KV 头、每头 64 维。配置不符会报错。层序由 D2 配方选择 |
| `normalization`、`swiglu`、`disable-bias-linear`、`attention-dropout`、`hidden-dropout` | 固定 RMSNorm、门控 MLP、无投影偏置、两种 dropout 均为 0。更改这些标志会报错 |
| `position-embedding-type`、`rotary-base`、`rotary-percent` | YAML 的位置编码标志固定为 `rope`。D2 全维旋转，其 S/F 基数由 `d2_layout.py` 选择。旧 Megatron 参数中的默认 `rotary_base=10000` 不能代表实际基数。显式传入两项未接入的旋转参数会报错。Inkling 的位置机制由其参考实现决定 |
| `vocab-size`、`make-vocab-size-divisible-by`、`tokenizer-type` | 控制框架的 tokenizer 与补齐信息。实际表行数由 SWE 词表版本固定，AILab 为 64,509 行，CopyTikTok 为 32,768 行。后者的 NullTokenizer 接收 32,767 再加一行。首尾共享由 `SWE_TIE` 和 `untie-embeddings-and-output-weights` 共同核对 |
| `seq-length`、`micro-batch-size`、`global-batch-size`、TP/PP/CP | 编号全量任务按 32,768 位置计算步数。编号云任务使用每卡微批量 1、纯 DP、全局批量等于 DP。下方本地无 MTP 学习率队列单独指定 GBS32。调整序列长度需同步修改全量计划、验收与评分窗口。`max-position-embeddings` 不决定滑窗宽度 |
| 学习率、warmup、调度、裁剪、WD、Adam 与 Muon 参数 | 传给优化器和调度器。编号作业还会按原配方验收，新增超参对照需同步配置 `d2_cloud.py`。当前梯度分组、输入表免衰减及共享策略由 `r3_recipe.py` 决定 |
| `transformer-impl`、`use-mcore-models` | 训练框架设置不会切换自定义主干和注意力内核。数据入口使用 `data_prefixes_and_weights`，训练器按同目录清单加载配对分片 |

### Job 3 独立词表对照

克隆 Job 2，在所有节点设置 `JOB_INDEX=3` 和 `SWE_MODE=full`。保留 Job 2 的代码入口、挂载、种子、训练会话顺序、32K 序列、CSCF × 3、无 MTP、余弦日程和 AILab 模板评分。Job 3 从头初始化，独立保存到 `swe22_r3_indexed_d2_cscfx3_untied_embwd0_nomtp_muon50_998d4f0b69d7_dp32_s3668`。不加载 Job 2 权重。

| 参数 | 优化器 | WD | 参数量 |
|---|---|---:|---:|
| `backbone.embed.weight` | AdamW | 0 | 33,028,608 |
| `backbone.lm_head.weight` | AdamW | 0.1 | 33,028,608 |
| 48 个块内投影矩阵 | Muon | 0.1 | 22,757,376 |
| 其余需衰减参数 | AdamW | 0.1 | 27,648 |
| 归一化等一维参数 | AdamW | 0 | 13,568 |

两张表独立初始化，输入表初始化标准差 0.02，直接查表，输入倍率 1.0。输出表初始化标准差为 1/√512。两表均使用 5e-3 → 5e-4，倍率 1。全局 WD 仍为 0.1，通过 Megatron 的 `no_wd_decay_cond` 将输入表加入原有免衰减名单。在脚本 3～5 启用，脚本 1、2 保持原有分组。首个 120 步探针、恢复和终点检查会将两张表各自的 FP32 主权重转回 BF16，与模型权重逐项核对，防止两表同形而分错组。

本组同时改变共享方式和输入表衰减，比较结果只代表组合效果。全量报告按第 74,767 步终点和两组相同的末段六点（含终点）分别比较。单独检验输入表衰减还需独立词表、两表 WD 均为 0.1 的对照。

### Job 4 原作分词和数据对照

克隆 Job 3，使用同一入口 `wisemlops/jobs/job_launcher_swe.sh`，所有节点设置 `JOB_INDEX=4`、`SWE_MODE=full`。移除旧任务的 `SWE_RUN_ID` 和路径覆盖值。沿用 Job 3 的 D2-CSCFx3、独立输入输出、输入倍率 1、输入表 WD 0、输出头 WD 0.1、无 MTP、Muon + AdamW 峰值 5e-3、余弦日程和种子 3668。独立初始化，32 卡目录为 `swe22_r3_indexed_d2_cscfx3_untied_embwd0_nomtp_muon50_copy_372fb8b28cb6_dp32_s3668`。

- 预热盘下 `ml_data/ml_data__copytiktok_swe_r2/swe_pretrain_21mix_indexed` 提供原作模板离线编码的双字段 IndexedDataset。核对索引清单 `4db412a474ec`、原始发布清单 `372fb8b28cb6`、21 路 1,756,559 条会话和 62,884,999,458 个 token。DP32 每次更新 1,048,576 个位置，一遍 59,972 步，最后 200,414 个补齐位置不参与损失。前 120 步计入当次全量日程。
- Turbo 任务根下的 `hf_model/copytiktok_swe_r2/{tokenizer.json,conjugates.npy}` 和 `swe_reference/` 已准备，按仓库固定哈希验收。Megatron `NullTokenizer` 只登记预编码 ID 范围，`vocab-size=32767` 包含附加保留行后为 32,768 行。主干 22,798,592，两张表各 16,777,216，模型合计 56,353,024。
- 索引验证损失沿用训练标签与末尾 EOS。终点评测使用 `swe_dev_original` 的原版参数区间，写 `score_original/summary.json`。495 条会话共 1,872,119 个工具参数 token、6,968,299 字节。另写 `score_original/copy_distance.json`，按原作规范化二元组的最近历史匹配分组，分列首次、1～256、257～1,024、1,025 以上和上次匹配在当前评分窗口外的贡献。各组总 bits 除以全体参数字节后相加等于主指标。不要把预热探针当成质量结果。
- [公开模型](https://huggingface.co/wchai/swe-pretrain-swarm-recipe-22.8m) 训练量为 119,943 × 524,288。完整语料多出 323,874 个位置。32 卡对照保持 Job 3 的全局批次，暂未对齐作者的更新次数、模型结构和训练器。

### Job 5 分层 RoPE 对照

克隆 Job 4，将统一入口的 `JOB_INDEX` 设为 `5`。默认 `SWE_MODE=full`，保留 DP32、32K、种子 3668、CopyTikTok 原模板、训练日程和评分。使用相同初值从第 0 步开始。Job 5 的目录为 `swe22_r3_indexed_d2_cscfx3_untied_embwd0_nomtp_muon50_copy_ropec_372fb8b28cb6_dp32_s3668`，重启只续训本目录。

| 全部 64 维 Q/K 做旋转 | 滑窗层 2、6、10 | 全局层 4、8、12 |
|---|---:|---:|
| Job 4 | 100,000 | 100,000 |
| Job 5 方案 C | 10,000 | 1,000,000 |

脚本自动设置 `SWE_D2_ROPE=C`。预检的 `settings.rope_bases`、训练目录的 `recipe.json` 中的 `ablation.rope_bases` 和 `score_original/summary.json` 都应记录 `{"s": 10000, "f": 1000000}`。独立评分按检查点配方恢复旋转频率，旧任务缺少字段时沿用两类均为 100,000。比较 Job 4 和 Job 5 可以检验两个 base 同时调整的影响，不能拆分各层单独贡献。

### 地区和数据路径

`JOB_REGION` 由提交人指定，省略时沿用乌兰。未知值会报错。云上挂载根目录是 `/opt/huawei/dataset/`。

| `JOB_REGION` | 地区 | 只读 `WARMUP_MTP_DATASET_HOME` | 可写 `MTP_DATASET_HOME` |
|---|---|---|---|
| `cn-north-9` | 乌兰 | `warmup_huashan_zhh_wulan_pfs` | `huashan_zhh_wulan_turbo/swe_cloud` |
| `cn-southwest-2` | 贵阳 | `warmup_huashan_zhh_guiyang_pfs` | `huashan_zhh_guiyang_turbo/swe_cloud` |

贵阳 Job 5 的提交环境如下。首次确认云上挂载可把 `SWE_MODE` 设为 `preflight`。预检通过后使用 `full`，作业会先跑 120 步探针再续训。

```bash
JOB_REGION=cn-southwest-2
JOB_INDEX=5
SWE_MODE=full
```

- 两地都要先完成相应数据目录的预热。`USE_OBS=0`、`copy_data_to_cache=false`，从 `$WARMUP_MTP_DATASET_HOME/ml_data` 直接读取训练、验证和 Dev。预热不可见时停止，默认等候 60 秒。`SWE_STAGE_CACHE` 不影响云上作业。
- `mount_dataset_mtp_task` 对应本区 Turbo 任务根。词表、同步标志、检查点、评分以及 `data-cache-path=$MTP_DATASET_HOME/megatron_data_cache` 均在此处。训练时将代码和校验过的词表暂存到节点本地。
- `huashan_obs_mtp_task` 和 `huashan_obs_ml_data` 分别对应本区 PFS 的 OBS 根地址及其 `/ml_data` 子目录。预热模式下这两个参数只描述来源，WiseMLOps 读取挂载路径。配置集中在 [cloud_job.sh](cloud_job.sh) 的 `swe_storage`。新增编号脚本沿用 `swe_prepare` 和 `"${swe_storage_args[@]}"`。
- 克隆旧作业时移除 `MTP_DATASET_HOME`、`WARMUP_MTP_DATASET_HOME`、`SWE_TOKENIZER_MIRROR_HOME` 等旧覆盖值。脚本会拒绝指向另一地区的已知挂载名。
- 用 `SWE ENV` 查找平台传入的 `REGION_NAME` 等候选值。入口只显示符合地区格式的值，其他区域字段只显示是否存在，跳过凭据相关字段。路由只看 `JOB_REGION`。贵阳 WebStudio 为 280T，云上训练为 376T。正式排期使用对应云上探针第 21～120 步的实测吞吐。

### Turbo 任务目录与检查点

Job 1～3 读取 `ml_data__ailab_swe_r2`，Job 4、5 读取 `ml_data__copytiktok_swe_r2`。两个 `indexed.json` 的 SHA-256 前缀分别为 `7a6f7ca2643e` 和 `4db412a474ec`。每套核对 436 个训练与验证文件的大小、原生索引哈希、词表、模板、参考代码和 Dev。训练入口前缀为 `swe_pretrain_21mix_indexed/part-000_text_document`，数据集按清单读取全部分片。AILab 的参考代码随数据预热，CopyTikTok 的参考代码从本区 Turbo 读取。

仅测速可设置 `SWE_MODE=probe`。原 32 卡脚本 1 的第 74,767 步终点、训练配方、探针与两套评分已在 Turbo 留存，经逐文件校验和 CPU 回读。原始完整记录和中间检查点保留在普通 PFS，历史评分中的路径指向当时的实际来源。同名同拓扑再次启动会识别终点，独立实验需设新的 `SWE_RUN_ID`。

### WiseMLOps 原版与 SWE 的保存逻辑

| 项目 | 原版 `wisemlops/launch.py` | 当前 SWE 云上脚本 |
|---|---|---|
| 目标位置 | `USE_OBS=0` 选 `mount_dataset_mtp_task`，`1` 选 `huashan_obs_mtp_task` | `USE_OBS=0`，任务根默认在 Turbo |
| 检查点 | 两种模式均先写 `/cache/outputs/ckpt/mcore/<job_name>`。开启 `sync_ckpt.enable` 后默认同步到任务根下同级目录 `ckpt/mcore/<job_name>`，也能单独指定 `src`、`dst` | `train.py` 将 `--save` 和续训 `--load` 指向 `$SWE_SAVE`，即 `$MTP_DATASET_HOME/ckpt/mcore/<run_id>`。关闭 `sync_ckpt`，直接读写该目录 |
| 日志 | 启用同步时，退出阶段将平台日志、TensorBoard、SwanLab 归档到目标目录下的 `0_logs`、`tensorboard`、`swanlab` | R3 的探针先写本机 `probe.log`，完成后逐节点归档到 `$SWE_SAVE/probe_logs/`。正式训练输出到平台，关闭 TensorBoard 和 SwanLab，未自动归档全程平台日志 |

原版 `SyncCKPT.copy_ckpt` 按 `interval` 定期检查，0.5B 参考作业配置为 60 秒。至少有两份本地 `iter_*` 时，每轮只复制最旧的一份，成功后删除该份本地目录。最新检查点与迭代号文件由 `exit()` 收尾同步。日志在同一收尾阶段复制。进程被强制终止时，最新检查点和日志可能来不及归档。数据选项 `copy_data_to_cache` 不控制上述同步。

### 词表预检和节点故障

每个节点先检查 `$MTP_DATASET_HOME/hf_model/ailab_swe_r2`。目录或文件缺失、挂载暂不可用时，立即尝试 `$SWE_TOKENIZER_MIRROR_HOME/hf_model/ailab_swe_r2`。镜像根目录默认是本区 Turbo 任务根。程序从同一来源完整读取 [SHA-256 清单](tokenizer_sha256.json) 中的 9 个文件，权限或哈希错误直接退出。每个节点打印 `SWE tokenizer`、实际来源和 `verified=9`。探针与正式训练共用本次校验的节点本地副本。训练结束后自动清理。

各节点在同一任务根目录的 `ckpt/mcore`、`outputs/flags` 和 `megatron_data_cache` 写入、回读并清理唯一临时文件。两地 Turbo 任务根均已准备上述目录。预检成功时输出 `SWE storage` 和 `read_write_ok`。预热盘清单、整套词表、任务目录各自的可见性等待上限由 `SWE_MOUNT_WAIT_SECONDS` 控制，默认各 60 秒。预检只验证本节点的读写。实际启动时，`ma_utils` 检查共享就绪标志，SWE 作业缺少节点时默认最多等待 300 秒并列出未就绪的节点。`WISEMLOPS_BARRIER_TIMEOUT_SECONDS` 可调整此上限，其他作业默认值 0 维持原行为。

### 历史记录 · 第 120 步旧作业恢复（已完成）

原 32 卡 Indexed 作业在第 120 步保存成功，旧脚本只保留了节点 0 的 `probe.log`。MindSpeed 的 `print_rank_last` 在全局 rank 31 输出逐步指标。旧日志无法计算该窗口的稳态吞吐。

用同一入口和原 4 × 8 拓扑设置 `JOB_INDEX=1`、`SWE_MODE=full`，保留原种子和检查点名，无须改 `SWE_RUN_ID`。确认启动日志有 `last=120 probe_end=240`。旧日志、模型、AdamW 步数、RNG 和 3,840 条样本的游标通过核验后，按原日程继续第 121–240 步，取 141–240 步计算稳态速度。核验通过后从第 241 步继续，共计仍为 74,767 步。若日志中已经存在逐步记录但缺步，仍会报错。

各节点在 `probe_logs/step_0000120/` 或 `probe_logs/step_0000240/` 写入独立的 `worker-<编号>.log`，通过 `ma_utils.BarrierContextManager` 同步。节点 0 汇总所有 rank 的梯度检查，从实际包含最后一个 rank 的日志读取 120 条指标，核对损失、跳步、NaN 和检查点后写 `probe.json`。原 `probe.log` 保留。

### 脚本 1～3 的 AILab 训练配置

| 项目 | 新入口配置 |
|---|---|
| 模型 | D2 系列，12 层，宽度 512，FFN 680，64,509 行 AILab 词表。主干 22,798,592，单份词表 33,028,608，Job 1、2 共 55,827,200 个参数，Job 3 共 88,855,808 个参数 |
| 共享与损失 | Job 1、2 的 lm_head 权重兼作输入，输入乘 0.45254834。Job 3 独立输入和输出，输入倍率 1。均关闭 +2、+3 MTP，保留角色权重、共轭 CE、dropout 和跨会话掩码 |
| 优化器 | Job 1 全部使用 AdamW。Job 2、3 的 48 个块内投影使用 Megatron muon-legacy，动量 0.95、Nesterov、5 次 Newton–Schulz、匹配系数 0.2。词表、短卷积核和归一化等使用 AdamW，β=(0.9, 0.95)，全局 WD 0.1，梯度裁剪 1.0，BF16，种子 3668 |
| 学习率 | Job 1 从峰值 0.0012 降到 0.00012，Job 2、3 从峰值 0.005 降到 0.0005。均为 cosine，前 2% 预热 |
| 数据 | AILab SWE R2 全量，21 路、1,756,559 条会话、78,398,042,433 个 token，从预热盘只读映射 |
| 32 卡 | 每卡一条 32,768 token 序列，DP32，GBS32，TP=PP=CP=1，每次更新 1,048,576 个位置，一遍 74,767 步 |
| 检查点 | 120 步探针、每 1,908 步及终点。在挂载根下 `ckpt/mcore/` 写入。Job 1 使用 `swe22_r3_indexed_d2_tied_nomtp_adam12_998d4f0b69d7_dp32_s3668`，新 Job 2 使用 `swe22_r3_indexed_d2_cscfx3_tied_nomtp_muon50_998d4f0b69d7_dp32_s3668` |

**操作与验收**

1. 新作业默认 `SWE_MODE=full`。先按完整日程（32 卡 AILab 74,767 步，CopyTikTok 59,972 步）训练 120 步。各节点核验本机梯度记录，主节点检查跳步、NaN、MTP 关闭、词表共享和衰减设置、模型权重、优化器分组与状态、RNG 和第 3,840 条样本的游标。在第 21–120 步计算每卡吞吐，在 `probe.json` 写出余下预计小时，打印 `SWE verified`。同一任务从第 121 步继续。首批样本不会重读，学习率不会重置。仅测速可设置 `SWE_MODE=probe` 后另用 full 恢复。
2. 仅预检可设 `SWE_MODE=preflight`。按平台变量 `MA_NUM_HOSTS` 与 `MA_NUM_GPUS` 推导卡数，核对两个挂载、训练清单和 WiseMLOps 参数。预检不启动 torchrun。
3. 中断后用同一入口、拓扑、种子及运行标识恢复。已有完整终点时跳过训练。复跑独立实验时，`SWE_RUN_ID` 作为本入口目录后缀，不要同时写同一目录。训练完成后仅在首节点 8 卡评测训练模板对应的 495 条会话，AILab 写入 `score_local/summary.json`，CopyTikTok 写入 `score_original/summary.json`。历史跨模板分数只留档。
4. 32 卡纯训练小时约为 74,767 × 32,768 ÷ 每卡吞吐 ÷ 3,600。Job 1 探针为 44,880 tokens/s/NPU，约 15.16 小时。按本机 2B 两种优化器吞吐比估算，Job 2 约 41,600 tokens/s/NPU，对应 16.36 小时、523 卡时。以实际探针修订，写盘、评分及排队另计。

**Job 2 选点**　原层序的 AILab 2B 等会话实验中，种子 3668 的 Muon 在 6e-4、1.2e-3 分别得到 0.249467、0.243848，同峰值 1.2e-3 的 AdamW 为 0.267704。该组使用独立输出头和 MTP。关闭 MTP、独立头的 0.4B 配对中，Muon 1.2e-3 的 D2-CFCSx3 为 0.511996，D2-CCFS-CFCSx2 为 0.593036。这些分数只对应历史结构。Job 2 按实验设定直接测试 5e-3 峰值，覆盖 Muon 和 AdamW 两组，含共享词表。DP32 下 2% 预热约 1,495 步，120 步探针仅覆盖预热初期。达到峰值前后还要检查 loss、梯度范数和跳步。训练恢复须使用各自的代码版本和目录。

**Job 1 选点**　0.4B 等会话初选中，AILab d2 的 3e-4、6e-4、1.2e-3 同模板 BPB 为 0.943512、0.870076、0.849296。3e-4 时单独共享为 0.917280，单独去 MTP 为 0.935491，吞吐分别为 50,931、52,455 tokens/s/NPU。任务 1 共享且无 MTP，全量 32 卡同模板 BPB 为 0.169080。单独的 LR 扫描使用独立输出头和 MTP，尚无法判断联合配置的最优点。GBS 从 8 增至 32，会改变更新次数。此次为独立的全量验证，沿用原来的 0.4B、2B 队列。

## R2 历史云上入口

分支 `zhanghengheng/dev_26.1.0_swe_pretrain_22m`。在 WiseMLOps 选择本分支，按 `JOB_REGION` 挂载本区 Turbo 和只读预热盘，入口使用 `wisemlops/jobs/mtp_pretrain_ailab_swe_22m.sh`。发布清单 SHA-256 前 12 位为 `998d4f0b69d7`。默认训练 22.8M 非词表参数的 d2，使用新版 AILab 严格逐位数字、广义 CJK、加 80 词的 64,509 行词表。完整训练只读一次 21 路混合语料。切换到单遍 Inkling 2 Mini 时设置 `SWE_ARM=inkling`。

### R2 启动与恢复

推荐先用本机同形状的单节点 8 卡验证，或在计划使用的拓扑上跑 120 步探针。云上实际吞吐需在目标拓扑测量。每卡一条 32,768 token 序列，TP、PP、CP 均为 1，DP 和全局批量等于总卡数。改变卡数时，全局批量和更新次数也会变化。不要在一次续训中切换卡数。

| 作业环境变量 | 行为 |
|---|---|
| `SWE_MODE=preflight` | 检查全量发布标记、21 路计数、分片长度、词表与 Dev 哈希，打印实际 token、步数和目录后退出。 |
| `SWE_MODE=probe` | 按全量日程从头跑 120 步，保存后退出。检查 8 卡或多机各 rank 的梯度、跳步、NaN、吞吐和显存。 |
| `SWE_MODE=full`（默认） | 从同一目录的最后完整检查点恢复模型、优化器、数据游标和 RNG，或从头开始。末步后在首节点评测训练模板。 |
| `SWE_RUN_ID` | 可选的独立实验名。默认含结构、清单摘要、总卡数及种子。复现实验用新名，恢复时保持原名。 |
| `SWE_EVAL=0` | 只训练。可用相同参数恢复已完成的作业并打开评分。 |

控制台出现 `SWE arm=...` 后可读取本次实际总步数及保存目录。检查点直接写入 Turbo 任务目录下的 `ckpt/mcore/<run_id>`。训练器在加载前检查 recipe，避免混用分词器、结构、日程或数据。每约 2B 个位置保存一次，退出与结束时另存。最后一个全局批次向上取整，用第 9 类屏蔽补齐位置，不重复采样。已存在的同名终点会跳过训练。

### 一遍 21 路数据的训练预算

新版 AILab 共 1,756,559 条会话，78,398,042,433 个 token。默认 d2 使用种子 3668，建议先在目标卡数设置 `SWE_MODE=probe`，确认 120 步后改为 `SWE_MODE=full`，保持卡数、种子和运行名不变。

| 卡数 / GBS | 总步数 | 末批补齐位置 | 每卡相对效率假设 | d2 训练小时 | d2 NPU·h |
|---:|---:|---:|---:|---:|---:|
| 8 | 299,065 | 52,927 | 1.00 | 55.53 | 444 |
| 16 | 149,533 | 315,071 | 0.95 | 29.23 | 468 |
| 32 | 74,767 | 839,359 | 0.90 | 15.42 | 494 |
| 64 | 37,384 | 1,887,935 | 0.85 | 8.17 | 523 |
| 128 | 18,692 | 1,887,935 | 0.80 | 4.34 | 555 |

时间以新版 AILab × d2 本机 8 卡第 21–120 步的 49,024 tokens/s/NPU 外推。未计排队、启动、数据暂存、评估和写盘。云上训练吞吐需在目标卡数实测。8 卡与本机保持相同全局批量，16 卡的全局批量加倍。在实验工作区用 `python forecast_r2.py "$RESULTS" "$RESULTS/forecast.csv"` 重算分档预算。100B 仅作通用预算估算，SWE 单遍按清单结束。

## 数据和评测

以下为发布源，路径相对所选地区的 PFS 根目录。云上读取使用前述预热盘和 Turbo 目录。本机使用 `/cache/swe22_r2` 下的快照，目录少一级 `ml_data/`。

- `hf_model/ailab_swe_r2/` 保存词表、JSON 工具模板、HF 配置和共轭表。工具返回按新版默认值 user_grouped 序列化。HF 导出设置 `split_special_tokens=true`，分隔符由原生 SentencePiece 识别，代码字符串中的字面量 `<s>` 不会成为文档分隔符。
- `ml_data/ml_data__ailab_swe_r2/swe_pretrain_21mix/ready.json` 为全量发布标记。每个 part 包含小端 uint16 输入 ID、uint8 未移位角色标签和文档索引。按顺序连续读取，单条会话不会跨文件，训练行可以跨文件。索引中的 offset 是分片内 token 偏移。配套分片按 SHA-256 回读验收后才发布 ready.json。prefix_2b.json 仅供本机初选和复验。
- 只按训练对应的消息和工具调用格式计算 AgenticBPB。AILab 使用 `swe_dev_local/`，CopyTikTok 和公开权重使用 `swe_dev_original/`。固定相同的 495 条 Flash Dev 会话，工具参数总 bits 除以 6,968,299 个 UTF-8 字节。校验训练清单与 Dev 的模板、分词器、BOS、EOS。IndexedDataset 和 Packed 共用评测规则，LR 选择、层序与 WSD 比较均遵循本规则。
- `swe_reference/` 固定上游参考、来源清单和许可证。数据处理代码用 `SWE_UPSTREAM` 读取作者版本。PFS 的 `ml_data__copytiktok_swe_r2` 也已全量发布。各编号分别校验对应的词表和发布哈希。

训练时以目标 token 最后一个字节归类。0 至 8 类依次为普通上下文、系统、用户、思考、回答、调用外壳、新参数、已见参数、复制来源。第 9 类只作无效位置。MTP 和共轭目标只参与训练。评测按官方字符偏移生成独立工具参数掩码，使用半窗重叠、前一位置预测和 FP32 logsumexp，汇总总 bits 除以总参数字节。原始四组训练均为 AdamW 基座对照，未复刻作者全部优化器、按时间采样和权重平均策略。

## 2026-12-18 双字段 IndexedDataset

原作业与在跑的本机队列继续使用 `SWE_DATA_FORMAT=packed`。在相同的 WiseMLOps 入口设置 `SWE_DATA_FORMAT=indexed` 即可启用原生索引。先用 `SWE_MODE=preflight` 验收，再按原流程跑 `probe` 和 `full`。默认运行名额外带 `_indexed`，两条路径分开存检查点。新路径已通过数据和启动参数检查，端到端 NPU 吞吐需要在空闲卡上单独测。

相对目录为 `ml_data/ml_data__ailab_swe_r2/`。CopyTikTok 在平行目录 `ml_data__copytiktok_swe_r2` 下使用相同的布局。两套词表均保留前 65,536 条会话的独立清单。

| 目录 | 用法 |
|---|---|
| `swe_pretrain_21mix` | 已核验的 R2 训练流，含文档明细与九类标签。原作业从这里读取。 |
| `swe_pretrain_21mix_indexed` | 新版训练集和训练期验证集，各字段都可直接用 Megatron IndexedDataset 打开。 |
| `swe_dev_original` | 作者原始渲染的 495 条 Flash Dev，供 CopyTikTok 和作者公开权重评分。 |
| `swe_dev_local` | 同一批会话的训练渲染版本，供训练期验证和 AILab 的 AgenticBPB 评分。 |
| `swe_reference` | 固定的上游模型、渲染和评分代码，附来源清单、许可证和校验信息。 |

### 如何对齐两个字段

`build_indexed.py` 用本分支的 `IndexedDatasetBuilder.add_document_np_bytes` 写入标准 `.bin/.idx`。一个会话对应一个 document 和一个 sequence。已有 token 和类别按原字节写入，转换无需重新分词。108 组训练分片各有 `part-NNN_text_document` 和 `part-NNN_categories_document` 两个前缀。有效载荷分别为 uint16 与 uint8，按索引记录的 token 长度对齐。验证集用 `valid_text_document` 和 `valid_categories_document`。每个输出二进制文件的 SHA-256 都必须与对应 R2 输入相同。全量清单为 `indexed.json`，两套词表的本机初选清单为 `indexed_prefix_2b.json`。

`indexed_swe.py` 用两个 Megatron GPTDataset 实例共享同一份 document、sample、shuffle 索引。原混合语料已经按会话 ID 确定性混排，读取时保持顺序。标准 IndexedDataset 负责按文档取切片，GPTDataset 实现跨文档拼接。每行读取 L+1 个位置，标签与类别同时右移取目标。末尾用虚拟文档补齐，类别 9 无损失。角色权重、共轭目标、MTP、文档注意力边界及最终评分逻辑沿用 R2。直接调用普通 pretrain_gpt.py 只读文本字段会丢失这些训练语义。

作者的 [数据构建脚本](https://github.com/wenhaochai/swe-pretrain/blob/3790e6bfa46cdea50c70f108475eb73aea0c4e49/data/build_splits.py#L85-L143) 先给每条会话渲染起始标记，编码时检查是否需要补 BOS，末尾再追加 EOS。[sr-49](https://github.com/wenhaochai/swe-pretrain-swarm/blob/939f4f433dc4afeb2f856befb0a0896b2762078a/sr-49/data-native-heavy-15m/recipe/train.py#L953-L998) 在换词表前记录这两个边界，再用目标词表的边界 ID 包住正文。R2 使用归档会话和固定词表，保留这套边界及角色规则。单遍顺序和按步退火沿用 R2，未引入作者基于时间的动态采样、重叠片段或在线重新拟合词表。

### 重建与验收

在 MindSpeed-LLM 根目录加载与训练相同的 CANN 和 Python 环境，设置 `SWE_UPSTREAM` 为固定的上游参考目录。下列示例由已经发布的本机 R2 数据生成独立的标准分片。可省去 `--remote` 只转换本机副本。每个完整 AILab 副本约占 235 GB。

```bash
export PYTHONPATH="$PWD:$PWD/experiments/swe_pretrain:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd experiments/swe_pretrain
tag=ml_data__ailab_swe_r2
python build_indexed.py "$CACHE/$tag" --remote "$PFS/ml_data/$tag"
python audit_indexed.py "$CACHE/$tag" "$CACHE" "$RESULTS/indexed_ailab.json" --expected "$RESULTS/prefixes.json"
python audit_indexed.py "$PFS/ml_data/$tag" "$PFS" "$RESULTS/indexed_pfs.json" --quick
python audit_controls.py "$DIGIT_CJK/ailab_slm" "$CACHE/hf_model/ailab_swe_r2" "$RESULTS/controls.json"
python bench_indexed.py "$CACHE" "$RESULTS/reader_cpu.json"
```

需要独立复跑本机矩阵时，用 `python local_matrix.py "$EXPERIMENT_ROOT" --cache "$CACHE" --data-format indexed`。复用已有精度回执和 8 卡互斥锁，结果保存在 `results/swe_pretrain/r2_indexed`，检查点保存在 `checkpoints/swe22/r2_indexed`。两套词表各前 61,040 行、2,000,158,720 个训练位置与原读取器逐行一致。完整训练 Dev 行、8 个 rank 的恢复游标及 DP8 至 DP128 的末批均已核对。最终原文和本地模板评分保留各自独立的会话及字节索引。

## 本机重建

以下命令在 `experiments/swe_pretrain` 下执行，环境变量指向已核对的原始快照。不要复用正在发布的输出目录。先按上游 build_extra 和 build_mix 生成并核对 21 路清单。固定的原始发布和训练源码版本见 [实验说明](README.md)。

```bash
python release_tokenizers.py "$CACHE" "$DIGIT_CJK/ailab_slm" "$PUBLISHED"
python index_mix.py "$COMBINED" "$FLASH/dev/sessions.jsonl.gz" "$CACHE/raw"
python dev_v2.py "$CACHE" "$FLASH/dev/sessions.jsonl.gz"
python audit_reference.py "$RECIPE/model.py" "$RECIPE/train.py" "$CACHE" "$FLASH/dev/sessions.jsonl.gz" "$RESULTS/role_audit.json"
python audit_dev.py "$CACHE" "$FLASH/dev" "$RESULTS/dev_audit.json"
python pack_mix.py "$CACHE" --workers 144 --copy-shards 64
python publish_reference.py "$SWE_UPSTREAM" "$COMBINED" "$PFS"
python publish_mix.py "$CACHE" "$PFS"
python audit_archive.py "$CACHE" "$RESULTS/archive_final.json" --all-exceptions
python audit_epoch.py "$CACHE" "$PFS" "$RESULTS/epoch.json"
python verify_packed.py "$CACHE" "$RESULTS/prefixes.json"
python check_local.py "$EXPERIMENT_ROOT" "$PUBLISHED" --cache "$CACHE"
python local_matrix.py "$EXPERIMENT_ROOT" --cache "$CACHE"
```

这里的 `$PFS` 指挂载根目录，`$COMBINED` 是原版 21 路合并目录。上游快照下需带固定版本的 source_receipt.json，核验清单见 [reference_sha256.json](reference_sha256.json)。本轮还用 `audit_archive.py` 的 `--prior-census` 读取旧版全量异常清单，额外回放了所有已知非对象参数，检查顺序、内容和写入的 ID、未移位角色类别。

审核通过后才使用 `local_matrix.py EXPERIMENT_ROOT`。本机队列在 `results/swe_pretrain/r2` 读取精度回执，按 0.4B 单种子、2B 双种子运行。每个 0.4B 组合先取 20 步预热和 100 步实测，按原日程的 120 步断点续训。训练结果和同模板评分的目录由词表、结构、档位及种子分开命名。

## CopyTikTok 全量与会话配对

2026-12-18 已完成 108 组训练分片和 495 条 Dev 的发布。两套词表覆盖的 1,756,559 条原始会话完全一致。CopyTikTok 一遍为 62,884,999,458 个 token，以 DP8、GBS8、32K 计算为 239,888 步。AILab 一遍为 78,398,042,433 个 token，需 299,065 步。不能把全量的长度比例直接用于小档位。

| CopyTikTok 清单 | SHA-256 |
|---|---|
| `swe_pretrain_21mix/ready.json` | `372fb8b28cb65e2166fa81ae859ed5bb812e331e419ee36ca58f7e978c302879` |
| `swe_pretrain_21mix_indexed/indexed.json` | `4db412a474ec981d059884d3bc923d086c8aaa60555e2d18176cd673ef14dd6a` |

初次构建的 CopyTikTok 前四组用于旧版 2B 实验。两套词表都已发布前缀时，可以在独立的本机暂存目录扩展 CopyTikTok。下列命令不启动训练。先将经校验的原始索引目录、词表及两个 Dev 目录链接到暂存区，保留原来的训练路径。上文的初次发布命令仅供空目录使用。

```bash
export PYTHONPATH="$PWD/../..:$PWD:$PYTHONPATH"
tag=ml_data__copytiktok_swe_r2
stage="$CACHE/copy_full_v1"
out="$RESULTS/copy_full_v1"
mkdir -p "$stage/$tag" "$out"
ln -s "$CACHE/raw" "$stage/raw"
ln -s "$CACHE/hf_model" "$stage/hf_model"
for sub in swe_dev_local swe_dev_original; do
    ln -s "$CACHE/$tag/$sub" "$stage/$tag/$sub"
done
python pack_mix.py "$stage" --kind copy --workers 76
python extend_copy_release.py "$stage" "$PFS/ml_data" "$PFS/ml_data" "$out" --workers 5 --io-workers 7
python paired_budget.py "$stage" "$PFS/ml_data" "$out/budgets.json"
python audit_indexed.py "$stage/$tag" "$CACHE" "$out/native_audit.json" --expected "$RESULTS/prefixes.json"
```

完整发布要逐文件核验已有和新增的分片。校验顺序、21 路来源统计、训练及 Dev 文件后才更新全量标记。读取全量前核对 `verified.json` 中的两份清单哈希。旧训练继续使用 `prefix_2b.json` 和 `indexed_prefix_2b.json`。中断后可在同一暂存目录继续分词与发布。云上 AILab 全量入口保持原样。

本机通过两套分词结果的会话 ID、仓库、来源及顺序做配对。以 CopyTikTok 预算内最后一条完整会话为界，在各自词表中累加 token，按每步 262,144 个位置向上取整。填充区和越界目标的权重为零。完整数据按一遍计算。按会话对齐后，更新步数和计算量会不同。

```bash
python paired_budget.py "$CACHE" "$CACHE" "$out/short.json" --short
python audit_paired.py "$CACHE" "$out/paired_audit.json"
python local_matrix.py "$EXPERIMENT_ROOT" --cache "$CACHE" --plan-only "$out/queue_preview.json"
```

`audit_paired.py` 需要本机两种格式的训练前缀和验证集。已经生成 `plan.json` 的历史实验保持原预算，未启动的作业按上一步生成的会话预算运行。续训命令和原来相同，队列记录在 `matched_queue.json`。训练状态和同模板 Dev 评分均已落盘的任务会跳过。只有同一词表、种子、步数及会话边界的两组结构才生成配对比较。

## R3 本机等会话复验

R3 已接管后续任务。保留 R2 输出和未修改的历史计划，使用独立的 `results/swe_pretrain/r3` 及 `checkpoints/swe22/r3`。在运行中的机器上先查看 `status.json` 和 `matrix.log`。下面的启动命令适用于新机器或调度器停止之后的续跑。

```bash
export PYTHONPATH="$PWD/../..:$PWD:$PYTHONPATH"
export SWE_UPSTREAM="${SWE_UPSTREAM:-$EXPERIMENT_ROOT/../hf_data/swe_pretrain_20261214/upstream}"
CACHE=${CACHE:-/cache/swe22_r2}
v="$EXPERIMENT_ROOT/results/swe_pretrain/r3"
mkdir -p "$v/audit" "$v/logs"
for tokenizer in copy ailab; do
    SWE_TOKENIZER="$tokenizer" python r3_audit.py "$v/audit/cpu_$tokenizer.json"
    SWE_TOKENIZER="$tokenizer" python r3_host_test.py "$v/audit/host_$tokenizer.json" --cache "$CACHE"
done
python r3_dryrun.py "$EXPERIMENT_ROOT" --cache "$CACHE"
python r3_matrix.py "$EXPERIMENT_ROOT" --cache "$CACHE" --plan-only
python -u r3_matrix.py "$EXPERIMENT_ROOT" --cache "$CACHE" >> "$v/matrix.log" 2>&1
```

此队列使用既有 R2 的前缀、审核回执和历史终点。继续同一个训练检查点时保持 8 卡和原拓扑。由 WiseMLOps 的本机入口启动所有新训练。0.4B 全部完成后按两个主干的最佳点并集生成 `shortlist.json`，不足两个点时补平均 BPB 次优点。2B 使用种子 3668 和 3669，按同模板 Dev 的仓库做配对统计。阶段报告为 `analysis_400m.json` 和 `analysis_2b.json`。阶段完成前保留现行全量训练设置。

首尾共享的 checkpoint 只有 `backbone.lm_head.weight`，模型按 recipe 中的输入倍率重新建立输入查表。无 MTP 保留共轭 CE 与角色权重。主线的 `muon-legacy` 只处理主干 block 内的线性层矩阵。所有词表参数、卷积核、归一化层、残差查询和训练期辅助头交给 AdamW。开跑共享与 Muon 阶段前分别执行 NPU 精度检查。出现不一致时查看对应 `logs/` 文件与 `status.json`。

### 第 5 阶段单独运行

在 `experiments/swe_pretrain` 下沿用以上环境变量。先用固定提交的 sr-49 训练源码核对固定步数 LR 曲线。主队列结束、分析和全量脚本复核完成后再运行 WSD。入口会先复查两档所有 cosine 的训练和评分。预览命令不会占用 NPU。

```bash
python sr49_schedule.py "$v/audit/sr49.py.txt" "$v/audit/sr49_schedule.json"
python r3_stage5.py "$EXPERIMENT_ROOT" --cache "$CACHE"
python -u r3_stage5.py "$EXPERIMENT_ROOT" --cache "$CACHE" --run >> "$v/logs/wsd.log" 2>&1
```

两主干分别选 AILab 的 2B 双种子平均同模板 BPB 最低的优化器及峰值。对照种子 3668，相同预算、独立词表、相同 MTP。先验证前 120 步及调度器状态，再从检查点继续。训练入口在当前进程使用 sr-49 固定步数曲线，避免原生 WSD 取整和首步偏移。独立记录 `analysis_wsd.json`，报告 WSD 减 cosine 的仓库配对差。当前不切换墙钟、动态批量或原作者分片优化器。

### 本地 8 卡复核云上 Job 2 的学习率

用 `r3_batch_lr.py` 读取原始等会话账本。GBS32、32K、MBS1，每卡累积 4 次。按整步的角色权重总和归一化，逐行应用原训练 mask。最后一批补齐且不计分，吞吐按 8 卡计算。此入口固定 D2-CSCF×3 首尾共享、AILab、无 MTP、余弦、Muon + AdamW，使用 WiseMLOps WebStudio 脚本。旧队列保留 GBS8。不能跨批量恢复训练。

```bash
export SWE_UPSTREAM=/path/to/swe_reference
python experiments/swe_pretrain/r3_batch_lr.py --cache "$DATA_ROOT" --saves "$SAVE_ROOT" \
    --results "$RESULT_ROOT" --budgets "$SESSION_LEDGER" --tier 2b --peak 60 --preview
```

`--peak` 单位为 1e-4。移除 `--preview` 前核对完整数据清单、同模板 Dev 和本机 8 卡空闲状态。缓存根下有 hf_model、ml_data__ailab_swe_r2 和 ml_data__copytiktok_swe_r2。结果目录使用独立子目录，复用已核验的 audit/cpu_ailab.json 分组清单。先跑 120 步精度与吞吐验收，再从同一检查点继续。按真实会话 token 数除以 1,048,576 向上取整，0.4B、2B 和 10B 对应 476、2,378 和 11,892 步。只将同形状同数据同种子下的结果用于云上学习率排序。
