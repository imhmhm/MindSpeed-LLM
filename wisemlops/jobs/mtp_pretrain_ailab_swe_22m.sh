#!/usr/bin/env bash
# 22.8M non-embedding parameters, one complete 21-source AILab epoch on Ascend.
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then source /usr/local/Ascend/nnal/atb/set_env.sh; fi
MTP_DATASET_HOME=${MTP_DATASET_HOME:-/opt/huawei/dataset/huashan_zhh_wulan_pfs}
MTP_SOURCE=${MTP_SOURCE:-/opt/huawei/schedule-train/algorithm/MindSpeed-LLM}
if [[ ! -f "$MTP_SOURCE/wisemlops/launch.py" ]]; then
    MTP_SOURCE=$(cd "$(dirname "$0")/../.." && pwd)
fi
export SWE_ARM=${SWE_ARM:-d2} SWE_TOKENIZER=ailab SWE_REV=r2 SWE_MANIFEST=ready.json
case "$SWE_ARM" in d2) width=680 ;; inkling) width=576 ;; *) echo "SWE_ARM must be d2 or inkling" >&2; exit 2 ;; esac
export MA_NUM_GPUS=${MA_NUM_GPUS:-8}
world=$(( MA_NUM_GPUS * ${MA_NUM_HOSTS:-1} ))
export USE_OBS=0 MIND_SPEED_LOG_LEVEL=ERROR
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050 HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export SWE_LOSS=swarm SWE_ATTENTION=split TASK_QUEUE_ENABLE=2 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export SWE_ASSETS="$MTP_DATASET_HOME" SWE_DATA="$MTP_DATASET_HOME/ml_data"
base="$SWE_DATA/ml_data__ailab_swe_r2"
export SWE_DEV="$base/swe_dev_local" SWE_UPSTREAM="$base/swe_reference"
mode=${SWE_MODE:-full}
case "$mode" in full|probe|preflight) ;; *) exit 2 ;; esac
export SWE_DATA_FORMAT=${SWE_DATA_FORMAT:-packed}
stage=()
case "$SWE_DATA_FORMAT" in
    packed) dataset=swe_pretrain_21mix; prefix=part-000.ids.u16; suffix= ;;
    indexed) dataset=swe_pretrain_21mix_indexed; prefix=part-000_text_document; suffix=_indexed; stage+=(--indexed) ;;
    *) echo 'SWE_DATA_FORMAT must be packed or indexed' >&2; exit 2 ;;
esac
if [[ ${SWE_STAGE_CACHE:-0} == 1 ]]; then
    export SWE_DATA=/cache/inputs/swe22_r2
    stage+=(--stage "$SWE_DATA")
fi
plan=$(python "$MTP_SOURCE/experiments/swe_pretrain/full_plan.py" "$MTP_DATASET_HOME" "$world" "${stage[@]}")
read -r steps interval tokens hash <<< "$plan"
seed=${SWE_SEED:-3668}
run_id=${SWE_RUN_ID:-swe22_r2${suffix}_${SWE_ARM}_${hash}_dp${world}_s${seed}}
[[ "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || exit 2
export SWE_SAVE="$MTP_DATASET_HOME/ckpt/mcore/$run_id"
echo "SWE arm=$SWE_ARM DP=$world GBS=$world tokens=$tokens steps=$steps checkpoint=$SWE_SAVE data_format=$SWE_DATA_FORMAT"
if [[ "$mode" == preflight ]]; then exit 0; fi
MTP_CODE_DIR=$(mktemp -d /cache/algorithm_swe22.XXXXXX)
cp -a "$MTP_SOURCE/." "$MTP_CODE_DIR/"
cd "$MTP_CODE_DIR"
export PYTHONPATH="$MTP_CODE_DIR:$MTP_CODE_DIR/experiments/swe_pretrain:${PYTHONPATH:-}"
if [[ -f "$SWE_SAVE/latest_checkpointed_iteration.txt" ]]; then
    last=$(cat "$SWE_SAVE/latest_checkpointed_iteration.txt")
    [[ "$last" =~ ^[0-9]+$ && "$last" -le "$steps" ]] || exit 2
else
    last=0
fi
extras=()
if [[ "$mode" == probe ]]; then
    if (( last >= 120 )); then echo 'Probe already complete'; exit 0; fi
    extras=(exit-interval=120)
fi
if (( last < steps )); then
    python wisemlops/launch.py --config wisemlops/configs/ailab_swe_22m.yaml \
        mount_dataset_mtp_task="$SWE_ASSETS" mount_dataset_ml_data="$SWE_DATA" \
        model_name=ailab_swe_r2 tokenizer_tag=ailab_swe_r2 dataset_name="$dataset" \
        "data_prefixes_and_weights=[$prefix]" \
        tensor-model-parallel-size=1 pipeline-model-parallel-size=1 context-parallel-size=1 \
        seq-length=32768 micro-batch-size=1 global-batch-size="$world" ffn-hidden-size="$width" \
        train-iters="$steps" seed="$seed" save-interval="$interval" eval-interval="$steps" \
        sync_ckpt.enable=false enable_tensorboard=false enable_swanlab=false "${extras[@]}"
fi
if [[ "$mode" == full && ${VC_TASK_INDEX:-0} == 0 && ${SWE_EVAL:-1} == 1 ]]; then
    ckpt=$(printf '%s/iter_%07d/mp_rank_00/model_optim_rng.pt' "$SWE_SAVE" "$steps")
    for view in original local; do
        if [[ ! -s "$SWE_SAVE/score_$view/summary.json" ]]; then
            torchrun --nnodes=1 --nproc-per-node="$MA_NUM_GPUS" --master-port=60555 \
                experiments/swe_pretrain/score_dev.py "$SWE_ARM" "$ckpt" "$base/swe_dev_$view" "$SWE_SAVE/score_$view"
        fi
    done
fi
