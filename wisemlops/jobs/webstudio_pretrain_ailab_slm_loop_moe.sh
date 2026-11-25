#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}" USE_OBS=0
export TASK_QUEUE_ENABLE=2 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MIND_SPEED_LOG_LEVEL=ERROR MA_NUM_GPUS=${MA_NUM_GPUS:-8}
arm=${1:?expected baseline, layer, middle, layer_fixed or parity}
shift
width=2048
options=()
case "$arm" in
    baseline) depth=28; experts=64 ;;
    layer_fixed) depth=28; experts=64; options+=(decoder-loop=layer) ;;
    layer) depth=14; experts=128; options+=(decoder-loop=layer) ;;
    middle) depth=20; experts=104; width=1792; options+=(decoder-loop=middle) ;;
    parity) depth=4; experts=4
        options+=(entry=experiments/decoder_loop/parity.py decoder-loop=layer)
        ;;
    *) exit 2 ;;
esac
python wisemlops/launch.py --config wisemlops/configs/ailab_slm_0_5b_pretrain.yaml \
    mount_dataset_mtp_task="${MTP_DATASET_HOME:-/home/ma-user/work/dataset/huashan_zhh_wulan_pfs}" \
    mount_dataset_ml_data="${ML_DATA_HOME:-/home/ma-user/work/dataset/warmup_huashan_zhh_wulan_pfs/ml_data}" \
    "data_prefixes_and_weights=['data_contamination_strict/siye_exams_zh_new_clean_text']" \
    copy_data_to_cache=true sync_ckpt.enable=false enable_swanlab=false enable_tensorboard=false \
    "spec=[mindspeed_llm.tasks.models.spec.qwen3_spec,layer_spec]" \
    optimizer=adam num-layers=$depth num-experts=$experts moe-router-topk=2 \
    moe-ffn-hidden-size=$width expert-model-parallel-size=$MA_NUM_GPUS \
    moe-router-load-balancing-type=aux_loss moe-aux-loss-coeff=0.001 \
    moe-grouped-gemm=true moe-token-dispatcher-type=alltoall_seq \
    moe-permutation-async-comm=true micro-batch-size=1 global-batch-size=$MA_NUM_GPUS \
    seq-length=4096 lr=0.0003 min-lr=0.00003 train-iters=15 save-interval=100000 \
    "${options[@]}" "$@"
