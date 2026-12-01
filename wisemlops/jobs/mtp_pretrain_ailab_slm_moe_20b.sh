#!/usr/bin/env bash
# WiseMLOps job: one full-GQA or d2 arm per allocation, seed 3668, EP8.
# ARM=d2|full, MODE=train|calibrate|score|smoke. See experiments/decoder_loop/CLOUD_20B.md.
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u
repo=${MTP_CODE_DIR:-/opt/huawei/schedule-train/algorithm/MindSpeed-LLM}
cd "$repo"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" USE_OBS=0 TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True MIND_SPEED_LOG_LEVEL=ERROR
export CONV_SINGLE_IMPL=aclnn CONV_INTERIOR_RECOMPUTE=0
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}
mtp=${MTP_DATASET_HOME:-/opt/huawei/dataset/huashan_zhh_wulan_pfs}
ml=${ML_DATA_HOME:-$mtp/ml_data}
arm=${ARM:-d2}
mode=${MODE:-train}
mixers=()
case "$arm" in
    full) ;;
    d2) mixers+=(hybrid-layer-pattern=ccfcscfcscfcscfcscfcscfcscfc sliding-window=256 conv-kernel-size=7 conv-ffn-hidden-size=4435) ;;
    *) echo "ARM must be full or d2" >&2; exit 2 ;;
esac
case "$mode" in train|calibrate|score|smoke) ;; *) echo "Unknown MODE=$mode" >&2; exit 2 ;; esac
export MA_NUM_GPUS=${MA_NUM_GPUS:-8}
nodes=${MA_NUM_HOSTS:-1}
if [[ $MA_NUM_GPUS != 8 || ! $nodes =~ ^(1|2|4)$ ]]; then
    echo "Expected 1, 2 or 4 nodes with 8 devices per node" >&2; exit 2
fi
if (( nodes > 1 )); then
    : "${MA_VJ_NAME:?Multi-node launch needs the platform rendezvous job name}"
    : "${MA_TASK_NAME:?Missing platform role}" "${VC_TASK_INDEX:?Missing platform node rank}"
fi
inputs=$mtp/looped_transformers/evaluation/2b_v1
export PROBE_WINDOWS="$inputs/frozen_windows.json" AILAB_TRANSFER_MANIFEST="$inputs/transfer_inputs.json"
export PROBE_DATA_ROOT="$ml/ml_data__ailab_slm"
out=${MOE_20B_ROOT:-$mtp/ckpt/mcore/ailab_slm_moe_20b}
if [[ $mode == smoke ]]; then out=$out/smoke; fi
run=$out/${arm}_3668
ckpt=$run/checkpoints
source_ckpt=$mtp/looped_transformers/checkpoints/local_2b/${arm}_3668
start=1716
target=19074
if [[ -f $ckpt/latest_checkpointed_iteration.txt ]]; then
    source_ckpt=$ckpt
    start=$(cat "$ckpt/latest_checkpointed_iteration.txt")
fi
[[ $start =~ ^[1-9][0-9]*$ ]] && (( start >= 1716 && start <= target )) || { echo "Invalid checkpoint step $start" >&2; exit 1; }
printf -v iteration 'iter_%07d' "$start"
for ep in {0..7}; do
    printf -v shard 'mp_rank_00_%03d/model_optim_rng.pt' "$ep"
    [[ -s $source_ckpt/$iteration/$shard ]] || { echo "Missing checkpoint $source_ckpt/$iteration/$shard" >&2; exit 1; }
done
mix=$(python - "$inputs" <<'PY'
import hashlib, json, sys
from pathlib import Path
spec=json.loads(Path("experiments/decoder_loop/moe_20b_inputs.json").read_text())
for name, expected in spec["panel_sha256"].items():
    if hashlib.sha256((Path(sys.argv[1])/name).read_bytes()).hexdigest()!=expected:
        raise ValueError(f"Changed frozen evaluation input {name}")
print(json.dumps([v for src in spec["sources"] for v in (src["weight"], src["prefix"])]))
PY
)
mkdir -p "$run"
launch() {
    python wisemlops/launch.py --config wisemlops/configs/ailab_slm_0_5b_pretrain.yaml \
        mount_dataset_mtp_task="$mtp" mount_dataset_ml_data="$ml" data_prefixes_and_weights="$mix" \
        copy_data_to_cache=false data-cache-path="$run/indices" mount_checkpoint_save_dir="$ckpt" \
        sync_ckpt.enable=false enable_tensorboard=true enable_swanlab=false \
        'spec=[mindspeed_llm.tasks.models.spec.qwen3_spec,layer_spec]' optimizer=adam \
        num-layers=28 num-experts=64 moe-router-topk=2 moe-ffn-hidden-size=2048 expert-model-parallel-size=8 \
        moe-router-load-balancing-type=aux_loss moe-aux-loss-coeff=0.001 moe-grouped-gemm=true \
        moe-token-dispatcher-type=alltoall_seq moe-permutation-async-comm=true "${mixers[@]}" \
        seed=3668 'split=999,1,0' seq-length=4096 micro-batch-size=2 global-batch-size=256 \
        lr=0.0003 min-lr=0.00003 lr-warmup-fraction=null lr-warmup-iters=19 lr-decay-style=WSD \
        lr-wsd-decay-style=cosine lr-wsd-decay-iters=1914 train-iters=$target eval-interval=1024 eval-iters=2 \
        save-interval=1716 no-save-optim=false no-save-rng=false no-load-optim=false no-load-rng=false \
        "$@"
}
end=$target
case "$mode" in calibrate) end=1836 ;; smoke) end=1717 ;; esac
if [[ $mode != score ]] && (( start < end )); then
    stop=()
    if (( end < target )); then stop+=("exit-interval=$end"); fi
    launch entry=experiments/decoder_loop/moe_20b.py load="$source_ckpt" ckpt-step="$start" \
        exit-on-missing-checkpoint=true override-opt_param-scheduler=true "${stop[@]}"
fi
if [[ $mode == calibrate ]]; then
    [[ -f $ckpt/latest_checkpointed_iteration.txt && $(<"$ckpt/latest_checkpointed_iteration.txt") -ge $end ]]
    exit
fi
export PROBE_CHECKPOINT="$ckpt" PROBE_STEP="$end" PROBE_OUTPUT="$run/holdout_$end.json"
[[ -f $ckpt/latest_checkpointed_iteration.txt && $(<"$ckpt/latest_checkpointed_iteration.txt") == "$end" ]] || { echo "Expected a complete checkpoint at $end" >&2; exit 1; }
if [[ $mode == score || ( $mode == train && $start == "$target" ) ]]; then
    launch entry=experiments/decoder_loop/moe_20b.py load="$ckpt" ckpt-step="$target" \
        exit-on-missing-checkpoint=true override-opt_param-scheduler=true skip-train=true
fi
launch entry=experiments/decoder_loop/heldout_domains.py
