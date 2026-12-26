#!/bin/bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

## ====== code dir ====== ##
MTP_SOURCE=${MTP_SOURCE:-/opt/huawei/schedule-train/algorithm/MindSpeed-LLM-2610-swe}
if [[ ! -f "$MTP_SOURCE/wisemlops/launch.py" ]]; then
    MTP_SOURCE=$(cd "$(dirname "$0")/../.." && pwd)
fi
MTP_CODE_DIR=${MTP_CODE_DIR:-/cache/algorithm}
if [[ ${SWE_MODE:-full} == preflight ]]; then
    MTP_CODE_DIR=$MTP_SOURCE
else
    mkdir -p "$MTP_CODE_DIR"
    cp -r "$MTP_SOURCE/." "$MTP_CODE_DIR/"
fi
cd "$MTP_CODE_DIR"
export PYTHONPATH="$PWD:$PWD/experiments/swe_pretrain:$PWD/wisemlops:${PYTHONPATH:-}"

export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050

export USE_OBS=0
MTP_DATASET_HOME="${MTP_DATASET_HOME:-/opt/huawei/dataset/huashan_zhh_wulan_turbo/swe_cloud}"
WARMUP_MTP_DATASET_HOME="${WARMUP_MTP_DATASET_HOME:-/opt/huawei/dataset/warmup_huashan_zhh_wulan_pfs}"  ## 预热盘挂载
export MIND_SPEED_LOG_LEVEL=ERROR

export SWE_ARM=d2 SWE_DATA_FORMAT=indexed
source experiments/swe_pretrain/cloud_job.sh
swe_prepare r3 cscf_muon_untied_embwd0 copy C

## ====== launch ====== ##
swe_run \
    python wisemlops/launch.py \
    --config wisemlops/configs/ailab_swe_22m.yaml \
    mount_dataset_mtp_task="$MTP_DATASET_HOME" \
    mount_dataset_ml_data="$WARMUP_MTP_DATASET_HOME/ml_data" \
    model_name=copytiktok_swe_r2 \
    tokenizer_tag=copytiktok_swe_r2 \
    tokenizer-type=NullTokenizer \
    vocab-size=32767 \
    preloaded_tokenizer_dir="$SWE_TOKENIZER_DIR" \
    dataset_name=swe_pretrain_21mix_indexed \
    data_prefixes_and_weights="[part-000_text_document]" \
    copy_data_to_cache=false \
    data-cache-path="$MTP_DATASET_HOME/megatron_data_cache" \
    tensor-model-parallel-size=1 \
    pipeline-model-parallel-size=1 \
    context-parallel-size=1 \
    seq-length=32768 \
    micro-batch-size=1 \
    global-batch-size="$world" \
    ffn-hidden-size=680 \
    untie-embeddings-and-output-weights=true \
    optimizer=muon-legacy \
    muon-legacy-matched-adamw-rms=0.2 \
    muon-legacy-momentum=0.95 \
    muon-legacy-ns-steps=5 \
    lr=0.005 \
    min-lr=0.0005 \
    lr-decay-style=cosine \
    lr-warmup-fraction=0.02 \
    weight-decay=0.1 \
    clip-grad=1.0 \
    adam-beta1=0.9 \
    adam-beta2=0.95 \
    train-iters="$steps" \
    save-interval="$interval" \
    eval-interval="$steps" \
    seed="$seed" \
    sync_ckpt.enable=false \
    enable_swanlab=false \
    enable_tensorboard=false
