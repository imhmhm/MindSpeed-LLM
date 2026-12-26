#!/bin/bash
# Shared SWE scheduling. The numbered WiseMLOps jobs own the exact launch command.
# Keep region selection independent of the numbered training recipes.
swe_storage() {
    export JOB_REGION=${JOB_REGION:-cn-north-9}
    local site other path
    case "$JOB_REGION" in
        cn-north-9)
            site=wulan
            other=guiyang
            SWE_PFS_OBS="obs://nsp-semtp-datafs-ailab-drcn-aiexplore-azs/aigc/data/6da8818c3f45481ea72d2a5e8d3f339f"
            ;;
        cn-southwest-2)
            site=guiyang
            other=wulan
            SWE_PFS_OBS="obs://nsp-semtp-datafs-p05-drcn-aiexplore-azs/aigc/data/3517b7511fcd4035b7da2c18791fe1c2"
            ;;
        *) echo "JOB_REGION must be cn-north-9 or cn-southwest-2" >&2; exit 2 ;;
    esac
    # Both regions use a read-only warmup mount and a separate writable task mount.
    export USE_OBS=0 SWE_PFS_OBS
    local turbo="/opt/huawei/dataset/huashan_zhh_${site}_turbo/swe_cloud"
    export MTP_DATASET_HOME=${MTP_DATASET_HOME:-$turbo}
    export WARMUP_MTP_DATASET_HOME=${WARMUP_MTP_DATASET_HOME:-/opt/huawei/dataset/warmup_huashan_zhh_${site}_pfs}
    export SWE_TOKENIZER_MIRROR_HOME=${SWE_TOKENIZER_MIRROR_HOME:-$turbo}
    for path in MTP_DATASET_HOME WARMUP_MTP_DATASET_HOME SWE_TOKENIZER_MIRROR_HOME; do
        if [[ ${!path} == *"huashan_zhh_${other}_"* ]]; then
            echo "$path conflicts with JOB_REGION=$JOB_REGION. Remove the previous region's override." >&2
            exit 2
        fi
    done
    export SWE_ASSETS="$MTP_DATASET_HOME" SWE_DATA="$WARMUP_MTP_DATASET_HOME/ml_data"
    swe_storage_args=(
        huashan_obs_mtp_task="$SWE_PFS_OBS"
        huashan_obs_ml_data="$SWE_PFS_OBS/ml_data"
        mount_dataset_mtp_task="$MTP_DATASET_HOME"
        mount_dataset_ml_data="$SWE_DATA"
        copy_data_to_cache=false
        data-cache-path="$MTP_DATASET_HOME/megatron_data_cache"
    )
}

swe_prepare() {
    profile=$1
    local recipe=d2_tied_nomtp_adam12
    unset SWE_R3 SWE_TIE SWE_MTP SWE_PAIRED_PREFIX SWE_SR49_FIXED SWE_STAGE_CACHE SWE_D2_PATTERN SWE_EMBED_NO_WD SWE_D2_ROPE
    export SWE_TOKENIZER="${3:-ailab}" SWE_REV=r2 SWE_MANIFEST=ready.json
    export SWE_LOSS=swarm SWE_ATTENTION=split TASK_QUEUE_ENABLE=2 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    swe_storage
    export WISEMLOPS_BARRIER_TIMEOUT_SECONDS=${WISEMLOPS_BARRIER_TIMEOUT_SECONDS:-300}
    local tag=ailab_swe_r2
    score_dir=score_local
    if [[ "$SWE_TOKENIZER" == copy ]]; then
        [[ $profile == r3 && $2 == cscf_muon_untied_embwd0 && $SWE_DATA_FORMAT == indexed ]] || exit 2
        tag=copytiktok_swe_r2
        score_dir=score_original
        # The read-only CopyTikTok release has no Python sources. Verify the reference on Turbo.
        export SWE_DEV="$SWE_DATA/ml_data__${tag}/swe_dev_original" SWE_UPSTREAM="$MTP_DATASET_HOME/swe_reference"
    else
        [[ $SWE_TOKENIZER == ailab ]] || exit 2
        export SWE_DEV="$SWE_DATA/ml_data__${tag}/swe_dev_local" SWE_UPSTREAM="$SWE_DATA/ml_data__${tag}/swe_reference"
    fi
    export MA_NUM_GPUS=${MA_NUM_GPUS:-8}
    nodes=${MA_NUM_HOSTS:-1}
    rank=${VC_TASK_INDEX:-0}
    [[ "$MA_NUM_GPUS" =~ ^[1-9][0-9]*$ && "$nodes" =~ ^[1-9][0-9]*$ && "$rank" =~ ^[0-9]+$ ]] || exit 2
    (( rank < nodes )) || exit 2
    world=$(( MA_NUM_GPUS * nodes ))
    mode=${SWE_MODE:-full}
    case "$mode" in full|probe|preflight) ;; *) echo "Invalid SWE_MODE=$mode" >&2; exit 2 ;; esac
    if [[ "$mode" != preflight && "$nodes" -gt 1 ]]; then
        : "${VC_TASK_INDEX:?}" "${MA_VJ_NAME:?}" "${MA_TASK_NAME:?}"
    fi
    local args=(--kind "$SWE_TOKENIZER" --warmup-home "$WARMUP_MTP_DATASET_HOME" --mount-wait "${SWE_MOUNT_WAIT_SECONDS:-60}")
    case "$SWE_DATA_FORMAT" in
        indexed) suffix=_indexed; args+=(--indexed) ;;
        packed) suffix= ;;
        *) echo "Invalid SWE_DATA_FORMAT=$SWE_DATA_FORMAT" >&2; exit 2 ;;
    esac
    if [[ $profile == r3 ]]; then
        export SWE_R3=1 SWE_TIE=1 SWE_MTP=0
        case "${2:-adam}" in
            adam) ;;
            cscf_muon|cscf_muon_untied_embwd0)
                export SWE_D2_PATTERN=cscfcscfcscf
                recipe=d2_cscfx3_tied_nomtp_muon50
                if [[ $2 == cscf_muon_untied_embwd0 ]]; then
                    export SWE_TIE=0 SWE_EMBED_NO_WD=1
                    recipe=d2_cscfx3_untied_embwd0_nomtp_muon50
                    if [[ $SWE_TOKENIZER == copy ]]; then recipe=${recipe}_copy; fi
                fi
                ;;
            *) exit 2 ;;
        esac
        args+=(--emit-prefix)
    fi
    if [[ -n ${4:-} ]]; then
        [[ $SWE_TOKENIZER == copy && $4 == C ]] || exit 2
        export SWE_D2_ROPE=C
        recipe=${recipe}_ropec
    fi
    echo "SWE node=$rank mode=$mode JOB_REGION=$JOB_REGION USE_OBS=$USE_OBS data_format=$SWE_DATA_FORMAT warmup=$SWE_DATA task=$SWE_ASSETS"
    # Keep the same verified HF files for the probe and the full launch on this node.
    local temp_root=/cache
    if [[ "$mode" == preflight ]]; then temp_root=${TMPDIR:-/tmp}; fi
    swe_tokenizer_tmp=$(mktemp -d "$temp_root/swe-tokenizer.XXXXXXXX")
    trap 'rm -rf -- "$swe_tokenizer_tmp"' EXIT
    export SWE_TOKENIZER_DIR="$swe_tokenizer_tmp/$tag"
    args+=(--tokenizer-cache "$SWE_TOKENIZER_DIR" --check-task-storage)
    args+=(--tokenizer-mirror-home "$SWE_TOKENIZER_MIRROR_HOME")
    local plan hash prefix_json
    plan=$(python experiments/swe_pretrain/full_plan.py "$MTP_DATASET_HOME" "$world" "${args[@]}")
    read -r steps interval tokens hash prefix_json <<< "$plan"
    seed=${SWE_SEED:-3668}
    [[ "$seed" =~ ^[0-9]+$ ]] || exit 2
    if [[ $profile == r3 ]]; then
        [[ -n "$prefix_json" ]] || exit 2
        export SWE_PAIRED_PREFIX="$prefix_json"
        run_id="swe22_r3${suffix}_${recipe}_${hash}_dp${world}_s${seed}${SWE_RUN_ID:+_${SWE_RUN_ID}}"
    else
        run_id=${SWE_RUN_ID:-swe22_r2${suffix}_${SWE_ARM}_${hash}_dp${world}_s${seed}}
    fi
    [[ "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || exit 2
}

swe_checkpoint() {
    # Read the actual WiseMLOps override before looking for any existing checkpoint.
    local arg width= name=$run_id
    for arg in "$@"; do
        if [[ $arg == ffn-hidden-size=* ]]; then
            width=${arg#*=}
        fi
    done
    if [[ ! $width =~ ^[1-9][0-9]*$ ]]; then
        echo "SWE requires a positive integer ffn-hidden-size" >&2
        exit 2
    fi
    export SWE_FFN_HIDDEN_SIZE="$width"
    case "$SWE_ARM:$width" in
        d2:680|inkling:576) ;;  # Preserve existing experiment directories.
        *) name="${name}_ffn${width}" ;;
    esac
    export SWE_SAVE="$MTP_DATASET_HOME/ckpt/mcore/$name"
    last=0
    if [[ -f "$SWE_SAVE/latest_checkpointed_iteration.txt" ]]; then
        last=$(cat "$SWE_SAVE/latest_checkpointed_iteration.txt")
        [[ "$last" =~ ^[0-9]+$ && "$last" -le "$steps" ]] || exit 2
    fi
    # The first multi-node launcher saved only worker 0. Preserve this evidence
    # and measure the next 120 steps on the same scheduler and sample cursor.
    probe_end=120
    if [[ $profile == r3 && $last == 120 && -f "$SWE_SAVE/probe.log" && ! -f "$SWE_SAVE/probe.json" ]] &&
        ! grep -q 'elapsed time per iteration' "$SWE_SAVE/probe.log"; then
        probe_end=240
    fi
    echo "SWE arm=$SWE_ARM ffn_hidden_size=$width DP=$world GBS=$world tokens=$tokens steps=$steps checkpoint=$SWE_SAVE last=$last probe_end=$probe_end"
}

swe_run() {
    swe_checkpoint "$@"
    local checker=experiments/swe_pretrain/d2_cloud.py
    if [[ "$mode" == preflight ]]; then
        if [[ $profile == r3 ]]; then
            # Pass the exact config and overrides following 'python wisemlops/launch.py'.
            SWE_PROBE_END="$probe_end" python "$checker" render "${@:3}"
        fi
        return 0
    fi
    if [[ $profile == r3 ]]; then
        if (( last > 0 && rank == 0 )); then
            python "$checker" resume "$last" "$world" "$steps" "$seed" "$probe_end"
        fi
        if (( last < probe_end )); then
            "$@" exit-interval="$probe_end" save-interval="$probe_end" 2>&1 | tee probe.log
            python "$checker" collect "$probe_end" "$world" "$steps" "$seed"
            last=$probe_end
        fi
        if [[ $mode == probe ]]; then return 0; fi
        if (( last < steps )); then
            "$@"
        fi
        if (( rank == 0 )); then
            python "$checker" verify "$steps" "$world" "$steps" "$seed"
        fi
    elif [[ $mode == probe ]]; then
        if (( last < 120 )); then "$@" exit-interval=120; fi
    elif (( last < steps )); then
        "$@"
    fi
    if [[ "$mode" == full && $rank == 0 && ${SWE_EVAL:-1} == 1 ]]; then
        local ckpt
        ckpt=$(printf '%s/iter_%07d/mp_rank_00/model_optim_rng.pt' "$SWE_SAVE" "$steps")
        if [[ ! -s "$SWE_SAVE/$score_dir/summary.json" ]]; then
            local score_args=()
            if [[ $SWE_TOKENIZER == copy ]]; then
                score_args+=(--copy-distances "$SWE_TOKENIZER_DIR/tokenizer.json")
            fi
            torchrun --nnodes=1 --nproc-per-node="$MA_NUM_GPUS" --master-port=60555 \
                experiments/swe_pretrain/score_dev.py "$SWE_ARM" "$ckpt" "$SWE_DEV" "$SWE_SAVE/$score_dir" "${score_args[@]}"
        fi
    fi
}
