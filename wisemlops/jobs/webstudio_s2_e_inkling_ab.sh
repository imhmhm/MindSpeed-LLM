#!/bin/bash
## s2 e-group inkling sconv A/B: a0 vs e1 (4x conv/layer) vs e1kv (K/V only),
## 4K dp4 r1 MBS8/GBS32 (the s2 4K production tier).
##   a0    base skeleton (same-day anchor)
##   e1    --sconv-mode full  k/v_sconv (pre-RoPE) + attn/mlp output convs, k4
##   e1kv  --sconv-mode kv    K/V convs only (decomposition arm)
## All convs zero-init + residual add-back => iter-1 forward bitwise == a0;
## any loss divergence is learned. Iso-param: e1 +0.061% / e1kv +0.020%
## (scripts/param_calc_s2e.py, inside the a0 ±1% band).
## Net-benefit accounting (user's MHC verdict): quality delta vs throughput
## cost vs what the same cost buys elsewhere — survey doc collects all three.
## Usage: bash webstudio_s2_e_inkling_ab.sh <iters>   (default 30 = smoke tier)
## Env: ASCEND_RT_VISIBLE_DEVICES (default 4,5,6,7), MASTER_PORT (default 60514).
set -u
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

CODE_DIR=/home/ma-user/work/dataset/huashan_zhh_wulan_turbo/github/MindSpeed-LLM
cd $CODE_DIR
export MA_NUM_GPUS=4
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-4,5,6,7}
MASTER_PORT=${MASTER_PORT:-60514}

export HCCL_CONNECT_TIMEOUT=1800
export CPU_AFFINITY_CONF=1
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export NPU_ASD_ENABLE=0
export MIND_SPEED_LOG_LEVEL=ERROR
export USE_OBS=0

MTP_DATASET_HOME=$HOME/work/dataset/huashan_zhh_wulan_pfs
ML_DATA_HOME=$HOME/work/dataset/warmup_huashan_zhh_wulan_pfs/ml_data
RUN_ROOT=$HOME/work/dataset/huashan_zhh_wulan_turbo/structure/runs

DATA_MIX="[1, 'dclm_top10/dclm_top_0_text', 1, 'siye_zh_edu_4p_combin/all_r13_b9_4plus_v0_text', 1, 'stack_edu/stack_edu_all_text', 0.4, 'megamath/megamath_web_0_text', 0.4, 'megamath/megamath_web_1_text', 0.05, 'data_contamination_strict/exams_zh_clean_text', 0.1, 'data_contamination_strict/siye_exams_zh_new_clean_text',]"

ITERS=${1:-30}
# warmup: DO NOT pass lr-warmup-iters — the base config sets lr-warmup-fraction
# 0.01 and megatron asserts they are mutually exclusive (2026-11-20: all three
# formal arms died at startup on this; smoke passed only because 0 is inert).
RTO=$((ITERS * 8 + 600))
SEQ=${SEQ:-4096}
MBS=${MBS:-8}
GBS=${GBS:-32}   # dp4: GBS = MBS*4

# LOSS_COMPUTE_MODE=chunk (11-20): e1/e1kv at 4K/mbs8 OOM the fp32-logits CE
# spike (7.88 GiB) that a0's knife-edge full-memory point still clears — the
# inserted convs retain ~2 GiB more activations. Chunked CE is the same
# engineering lever the long-seq arms use; set for ALL arms (same-day same-mode
# anchor) when the env is non-empty.
LOSS_EXTRA=()
[ -n "${LOSS_COMPUTE_MODE:-}" ] && LOSS_EXTRA+=(loss-compute-mode=$LOSS_COMPUTE_MODE)

ARMS=${ARMS:-"a0 e1 e1kv"}
for arm in $ARMS; do
  case $arm in
    a0)   CONFIG=wisemlops/configs/ailab_slm_0_5b_pretrain.yaml;    EXTRA=() ;;
    e1)   CONFIG=wisemlops/configs/ailab_slm_0_5b_e1_pretrain.yaml;   EXTRA=() ;;
    e1kv) CONFIG=wisemlops/configs/ailab_slm_0_5b_e1kv_pretrain.yaml; EXTRA=() ;;
  esac

  run_dir=$RUN_ROOT/inks2_${arm}_4k_i${ITERS}
  log=$run_dir/train.log
  mkdir -p $run_dir

  MASTER_PORT=$MASTER_PORT timeout $RTO python wisemlops/launch.py \
      --config $CONFIG \
      mount_dataset_mtp_task=$MTP_DATASET_HOME \
      mount_dataset_ml_data=$ML_DATA_HOME \
      data_prefixes_and_weights="$DATA_MIX" \
      copy_data_to_cache=true \
      data-cache-path=$RUN_ROOT/data_cache \
      seq-length=$SEQ \
      max-position-embeddings=$SEQ \
      train-iters=$ITERS \
      log-interval=1 \
      eval-interval=100000 \
      eval-iters=0 \
      save-interval=$ITERS \
      sync_ckpt.enable=false \
      enable_swanlab=false \
      enable_tensorboard=false \
      micro-batch-size=$MBS \
      global-batch-size=$GBS \
      context-parallel-size=1 \
      "${EXTRA[@]}" "${LOSS_EXTRA[@]}" \
      > >(tee $log) 2>&1
  rc=$?

  n=$(grep -cE "iteration +[0-9]+/ +${ITERS}" $log 2>/dev/null || true)
  if [ "$n" -ge "$ITERS" ]; then
    grep -oE "iteration +[0-9]+/ +${ITERS} \|.*elapsed time per iteration \(ms\): [0-9.]+" $log \
      | awk '{for(i=1;i<=NF;i++) if($i=="(ms):"){ms=$(i+1); it=substr($2,1,index($2,"/")-1)+0; if(it>=10) print ms}}' \
      | sort -n | awk -v arm=$arm -v iters=$ITERS -v gbs=$GBS \
        '{a[NR]=$1} END{if(NR%2) x=a[(NR+1)/2]; else x=(a[NR/2]+a[NR/2+1])/2; printf "INKS2 %s iters=%s med_ms=%.1f tok_per_s_per_npu=%.0f\n", arm, iters, x, gbs*4096*1000/x/4}'
    grep -oE "iteration +[0-9]+/ +${ITERS} \|.*lm loss: [0-9.E+-]+" $log | tail -1 \
      | grep -oE "lm loss: [0-9.E+-]+" | sed "s/^/INKS2 ${arm} final /"
    # tail-100 loss mean (formal-tier comparison metric; iters>100 only)
    if [ "$ITERS" -gt 100 ]; then
      grep -oE "iteration +[0-9]+/ +${ITERS} \|.*lm loss: [0-9.E+-]+" $log \
        | grep -oE "lm loss: [0-9.E+-]+" | grep -oE "[0-9.E+-]+$" | tail -100 \
        | awk -v arm=$arm '{s+=$1; n++} END{if(n) printf "INKS2 %s tail100 mean=%.4f (n=%d)\n", arm, s/n, n}'
    fi
    # iter-1 loss (bitwise-comparability probe vs a0)
    grep -oE "iteration +1/ +${ITERS} \|.*lm loss: [0-9.E+-]+" $log | tail -1 \
      | grep -oE "lm loss: [0-9.E+-]+" | sed "s/^/INKS2 ${arm} iter1 /"
  else
    echo "INKS2 $arm INCOMPLETE rc=$rc logged=$n/$ITERS"
  fi
done
echo "INKS2 DONE iters=$ITERS"
