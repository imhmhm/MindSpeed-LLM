# wisemlops 训练脚本的目录组织要求

launch.py 启动训练前会拷数据、拷断点、拷 tokenizer、回传结果，因此对挂载盘上的目录结构有硬性要求。

**图例：★ = 跑之前必须自己放好的目录，缺了直接报错；无标记 = launch.py 自动创建 / 自动写回，不用准备。**

## 两个根目录

| 变量名（launch.py 键） | 本文叫法 | 典型值 |
|---|---|---|
| `mount_dataset_mtp_task` | 任务根目录 | `~/work/dataset/huashan_zhh_guiyang_pfs`（挂载盘根） |
| `mount_dataset_ml_data` | 数据根目录 | `$MTP_DATASET_HOME/ml_data` |

两个值都在 job shell 里传（`USE_OBS=0` 挂载模式）；`USE_OBS=1` 时换成 `huashan_obs_mtp_task` /
`huashan_obs_ml_data`，目录结构完全相同，只是根在 OBS 上。

## 最少自备清单（只有这三样要提前放好）

| ★ 必须自备 | 什么时候要 | 用途 |
|---|---|---|
| ★ `任务根目录/hf_model/<model_name>/` | 永远要 | tokenizer / HF 配置 |
| ★ `任务根目录/ckpt/mcore/<load_name>/iter_XXXXXXXX/` | 仅续训（shell 传了 `load_name`/`load_iter`） | 断点来源 |
| ★ `数据根目录/ml_data__<标签后缀>/<dataset_name>/<prefix>.bin + .idx` | 永远要 | megatron 格式训练数据 |

其余一切（保存目录、tensorboard、多机标志、`/cache`）都由 launch.py 自动生成或训练后自动写回。

## 任务根目录（`mount_dataset_mtp_task`）

```
任务根目录/                                     ← mount_dataset_mtp_task
├── hf_model/                                    ★ 必须自备
│   └── <model_name>/                            ← yaml 的 model_name，如 ailab_slm_0_5b____v2
│       ├── tokenizer.json / tokenizer_config.json
│       └── config.json ...
├── ckpt/
│   └── mcore/
│       ├── <load_name>/                         ★ 必须自备（仅续训时；可带子目录）
│       │   └── iter_XXXXXXXX/                   ← load_iter 补零 7 位，如 iter_0080000
│       │       └── mp_rank_00_000/model_optim_rng.pt   ← pp>1 时按 mp_rank_XX_YYY 分片，
│       │                                           launch.py 只拷本节点负责的段；pp=1 整目录拷
│       └── <job_name>/                          ← 自动：训练保存到这里
│           ├── iter_XXXXXXXX/mg2hf/iter_XXXXXXXX/   ← mcore2hf_after_training 开启时的 HF 导出
│           └── 0_logs/ tensorboard/ swanlab/ ray_logs/   ← 自动归档的日志
└── outputs/flags/<webstudio|mtp>/               ← 自动：多机就绪标志
    └── spod_info/000/<super_pod_id>_<server_index>/   ← 910C 超节点拓扑重排 NODE_RANK 用
```

- 启动时 tokenizer 无条件拷到 `/cache/inputs/hf_model/<model_name>`，并覆盖 `--tokenizer-name-or-path`（validate 的必填项由它满足）。
- `latest_checkpointed_iteration.txt` 不用自带，拷完断点后自动生成。
- `<job_name> = {webstudio|mtp}_{时间戳}__{model_name}__{ckpt_tag}`；`ckpt_tag` 是 `load_name`
  去掉 tp/pp 布局段后的最后一段（如 `Qwen3-0.6B-Base/tp1pp1` → `Qwen3-0.6B-Base`）。
- 续训时 shell 没传 `rotary-base` 的话，自动从断点读（优先级 shell > ckpt > yaml）。

## 数据根目录（`mount_dataset_ml_data`）

```
数据根目录/                                      ← mount_dataset_ml_data
└── ml_data__<tokenizer_tag>[_<seq_len>[_pack]][_reranker]/   ★ 必须自备
    └── <dataset_name>/                          ★ 必须自备
        ├── <prefix>.bin + <prefix>.idx          ★ 必须自备
        └── <子目录>/<prefix>.bin + .idx         ← prefix 可带子目录（如 dclm_top10/dclm_top_0_text）
```

目录名后缀规则（`launch.py pre_tasks`）：

| 条件 | 拼接 | 例子 |
|---|---|---|
| `is_pretrain_data: true` | 无后缀 | `ml_data__ailab_slm`、`ml_data__qwen3` |
| 非预训练 | `_<seq-length>` | `ml_data__ailab_slm_4096` |
| 且 `is_pack_varlen_data: true` | 再加 `_pack` | `ml_data__ailab_slm_32768_pack` |
| 且 `stage: reranker` | 再加 `_reranker` | `ml_data__ailab_slm_4096_reranker` |

数据选择两种方式（互斥，同 megatron 语义）：

- 单一混合：`dataset_name` + `data_prefixes_and_weights`（可带权重 `[1, 'a/text', 0.4, 'b/text']`，
  或不带权重按数据量自动配比）；只给 `dataset_name` 时前缀默认等于目录名。
- 按 split 独立：`{train,valid,test}_dataset_name` + 对应 `*_data_prefixes_and_weights`，此时 `split`
  被丢弃；各 split 必须用同一 tokenizer/序列长度/打包方式预处理，只允许子目录名不同。

## 本机缓存（`/cache`，全部自动，不用准备）

```
/cache/inputs/   data/<dataset_name>/、ckpt/mcore/<load_name>/、hf_model/<model_name>/   ← 拷贝落盘
/cache/outputs/  ckpt/mcore/<job_name>/（--save）、tensorboard/、swanlab/                ← 训练写
```

`copy_data_to_cache=true` 时数据先进 `/cache/inputs/data` 再喂给 megatron，并置 `--no-shared-storage`
（`USE_OBS=1` 强制开；挂载模式默认关，直接读数据根目录原地）。`sync_ckpt.enable=true` 时后台线程周期性
把最旧的 `iter_*` 从 `/cache` 搬到任务根目录的 `ckpt/mcore/<job_name>/` 并删本地，收尾再搬最后一份和日志。

## 一次典型调用对照（`wisemlops/jobs/mtp_sft_ailab_slm_0_5b_v2.sh`，入库 demo）

```
mount_dataset_mtp_task = $MTP_DATASET_HOME                  （任务根目录）
mount_dataset_ml_data  = $MTP_DATASET_HOME/ml_data          （数据根目录）
tokenizer_tag = ailab_slm + 非预训练(_32768) + is_pack_varlen_data(_pack)
  → 数据目录  数据根目录/ml_data__ailab_slm_32768_pack/MegaScience/MegaScience__knapsack.{bin,idx}
model_name    = ailab_slm_0_5b____v2
  → tokenizer 任务根目录/hf_model/ailab_slm_0_5b____v2/
load_name = slm_archv2_muon_pretrain_8t_v12_lr5e3_muon_cooldown_mtp01_v6v4_320b / load_iter = 80000
  → 断点      任务根目录/ckpt/mcore/slm_archv2_..._320b/iter_0080000/
mcore2hf_after_training.iters = [5, 10]
  → 训练后自动导出 HF 到 任务根目录/ckpt/mcore/<job_name>/iter_XXXXXXXX/mg2hf/
```
