# 22.8M SWE-PreTrain 全量作业

分支 `zhanghengheng/dev_26.1.0_swe_pretrain_22m`。在 WiseMLOps 选择本分支，挂载 `huashan_zhh_wulan_pfs`，入口使用 `wisemlops/jobs/mtp_pretrain_ailab_swe_22m.sh`。发布清单 SHA-256 前 12 位为 `998d4f0b69d7`。默认训练 22.8M 非词表参数的 d2，使用新版 AILab 严格逐位数字、广义 CJK、加 80 词的 64,509 行词表。完整训练只读一次 21 路混合语料。切换到单遍 Inkling 2 Mini 时设置 `SWE_ARM=inkling`。

## 启动与恢复

推荐先用本机同形状的单节点 8 卡验证，或在计划使用的拓扑上跑 120 步探针。云上实际吞吐需在目标拓扑测量。每卡一条 32,768 token 序列，TP、PP、CP 均为 1，DP 和全局批量等于总卡数。改变卡数时，全局批量和更新次数也会变化。不要在一次续训中切换卡数。

| 作业环境变量 | 行为 |
|---|---|
| `SWE_MODE=preflight` | 检查全量发布标记、21 路计数、分片长度、词表与 Dev 哈希，打印实际 token、步数和目录后退出。 |
| `SWE_MODE=probe` | 按全量日程从头跑 120 步，保存后退出。检查 8 卡或多机各 rank 的梯度、跳步、NaN、吞吐和显存。 |
| `SWE_MODE=full`（默认） | 从同一目录的最后完整检查点恢复模型、优化器、数据游标和 RNG，或从头开始。末步后在首节点评测原文和本地模板。 |
| `SWE_STAGE_CACHE=1` | 将训练用的 ID 和类别分片逐文件复制到每台机器的 /cache，再检查 SHA-256。每台需留足约 250 GB 缓存空间。默认直接映射 PFS 文件。 |
| `SWE_RUN_ID` | 可选的独立实验名。默认含结构、清单摘要、总卡数及种子。复现实验用新名，恢复时保持原名。 |
| `SWE_EVAL=0` | 只训练。可用相同参数恢复已完成的作业并打开评分。 |

控制台出现 `SWE arm=...` 后可读取本次实际总步数及保存目录。PFS 直接写入 `ckpt/mcore/<run_id>`。训练器在加载前检查 recipe，避免混用分词器、结构、日程或数据。每约 2B 个位置保存一次，退出与结束时另存。最后一个全局批次向上取整，用第 9 类屏蔽补齐位置，不重复采样。已存在的同名终点会跳过训练。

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

以下路径均相对 `/opt/huawei/dataset/huashan_zhh_wulan_pfs`。本机使用 `/cache/swe22_r2` 下的快照，目录少一级 `ml_data/`。

- `hf_model/ailab_swe_r2/` 保存词表、JSON 工具模板、HF 配置和共轭表。工具返回按新版默认值 user_grouped 序列化。HF 导出设置 `split_special_tokens=true`，分隔符由原生 SentencePiece 识别，代码字符串中的字面量 `<s>` 不会成为文档分隔符。
- `ml_data/ml_data__ailab_swe_r2/swe_pretrain_21mix/ready.json` 为全量发布标记。每个 part 包含小端 uint16 输入 ID、uint8 未移位角色标签和文档索引。按顺序连续读取，单条会话不会跨文件，训练行可以跨文件。索引中的 offset 是分片内 token 偏移。配套分片按 SHA-256 回读验收后才发布 ready.json。prefix_2b.json 仅供本机初选和复验。
- `swe_dev_original/` 使用作者原文，以工具参数总 bits 除以 UTF-8 总字节数，作为跨词表对照。新 AILab 训练使用本地模板，原文本身存在模板分布差异。另看 `swe_dev_local/` 的同模板诊断。两份评测均覆盖 495 条，保留模型原本的 BOS 约定。两个分数不混排。
- `swe_reference/` 固定上游参考、来源清单和许可证。数据处理代码用 `SWE_UPSTREAM` 读取作者版本。PFS 的 `ml_data__copytiktok_swe_r2` 只有本机 2B 所需的训练前缀和 Dev，不能作为 CopyTikTok 全量训练入口。

训练时以目标 token 最后一个字节归类。0 至 8 类依次为普通上下文、系统、用户、思考、回答、调用外壳、新参数、已见参数、复制来源。第 9 类只作无效位置。MTP 和共轭目标只参与训练。评测按官方字符偏移生成独立工具参数掩码，使用半窗重叠、前一位置预测和 FP32 logsumexp，汇总总 bits 除以总参数字节。原始四组训练均为 AdamW 基座对照，未复刻作者全部优化器、按时间采样和权重平均策略。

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

审核通过后才使用 `local_matrix.py EXPERIMENT_ROOT`。本机队列在 `results/swe_pretrain/r2` 读取精度回执，按 0.4B 单种子、2B 双种子运行。每个 0.4B 组合先取 20 步预热和 100 步实测，按原日程的 120 步断点续训。训练结果和原文评分的目录由词表、结构、档位及种子分开命名。
