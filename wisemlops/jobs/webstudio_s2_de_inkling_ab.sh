#!/bin/bash
## s2 d×e ablation: does the inkling sconv gain survive ON TOP of the d-group
## hybrid stack (conv-as-mixer)? Fair setting = same-day, same recipe, same
## data as the e-group round (docs/inkling2_sconv_survey_ab.md §10, task #80).
##   a0     base skeleton (same-day anchor)
##   d1     19c/5f/4s hybrid, conv-ffn 4435 (the d axis alone)
##   d1e1kv d1 + K/V k4 sconv on the 9 attention layers only ('c' layers are
##          skipped by construction — build_layer swaps their mixer spec away)
##   d1e1   d1 + 4x k4 sconv on the 9 attention layers (K/V + attn/mlp outs)
## Zero-init convs draw no RNG -> d1e1/d1e1kv iter-1 == d1 bitwise (same seed);
## d1 itself is NOT bitwise-comparable to a0 (conv mixer re-inits) — d1 is its
## own anchor for the e deltas. Iso-param vs a0 565.24M: d1e1kv +0.0065% /
## d1e1 +0.0196% (inside ±1% band; d1 itself block-exact per param_calc_s2bcd).
## Net-benefit accounting per the MHC rule: quality delta vs throughput cost vs
## same-cost alternative — all three columns collected per arm.
## Usage: bash webstudio_s2_de_inkling_ab.sh <iters>   (default 30 = smoke tier)
## Env: ASCEND_RT_VISIBLE_DEVICES (default 4,5,6,7), MASTER_PORT (default 60524),
##      LOSS_COMPUTE_MODE (export non-empty to set loss-compute-mode, e.g. chunk).
set -u
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

CODE_DIR=/home/ma-user/work/dataset/huashan_zhh_wulan_turbo/github/MindSpeed-LLM
cd $CODE_DIR
export MA_NUM_GPUS=4
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-4,5,6,7}
MASTER_PORT=${MASTER_PORT:-60524}

export HCCL_CONNECT_TIMEOUT=1800
export CPU_AFFINITY_CONF=1
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export NPU_ASD_ENABLE=0
export MIND_SPEED_LOG_LEVEL=ERROR
export USE_OBS=0
export SCONV_RECOMPUTE=1

MTP_DATASET_HOME=$HOME/work/dataset/huashan_zhh_wulan_pfs
ML_DATA_HOME=$HOME/work/dataset/warmup_huashan_zhh_wulan_pfs/ml_data
RUN_ROOT=$HOME/work/dataset/huashan_zhh_wulan_turbo/structure/runs

DATA_MIX="[1, 'dclm_top10/dclm_top_0_text', 1, 'siye_zh_edu_4p_combin/all_r13_b9_4plus_v0_text', 1, 'stack_edu/stack_edu_all_text', 0.4, 'megamath/megamath_web_0_text', 0.4, 'megamath/megamath_web_1_text', 0.05, 'data_contamination_strict/exams_zh_clean_text', 0.1, 'data_contamination_strict/siye_exams_zh_new_clean_text',]"

ITERS=${1:-30}
# warmup: DO NOT pass lr-warmup-iters — configs set lr-warmup-fraction and
# megatron asserts mutual exclusivity (2026-11-20 all-arm startup crash).
RTO=$((ITERS * 8 + 600))
SEQ=${SEQ:-4096}
MBS=${MBS:-6}
GBS=${GBS:-24}   # dp4: GBS = MBS*4 (mbs8 = the e-group OOM tier; start at the
                 # proven mbs6 rung for the smoke, ladder up per arm if it clears)

LOSS_EXTRA=()
[ -n "${LOSS_COMPUTE_MODE:-}" ] && LOSS_EXTRA+=(loss-compute-mode=$LOSS_COMPUTE_MODE)

ARMS=${ARMS:-"a0 d1 d1e1kv d1e1"}
for arm in $ARMS; do
  case $arm in
    a0)     CONFIG=wisemlops/configs/ailab_slm_0_5b_pretrain.yaml;      EXTRA=() ;;
    d1)     CONFIG=wisemlops/configs/ailab_slm_0_5b_d1_pretrain.yaml;   EXTRA=() ;;
    d1e1kv) CONFIG=wisemlops/configs/ailab_slm_0_5b_d1e1kv_pretrain.yaml; EXTRA=() ;;
    d1e1)   CONFIG=wisemlops/configs/ailab_slm_0_5b_d1e1_pretrain.yaml;   EXTRA=() ;;
  esac

  run_dir=$RUN_ROOT/inks2de_${arm}_4k_i${ITERS}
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
        '{a[NR]=$1} END{if(NR%2) x=a[(NR+1)/2]; else x=(a[NR/2]+a[NR/2+1])/2; printf "INKS2DE %s iters=%s med_ms=%.1f tok_per_s_per_npu=%.0f\n", arm, iters, x, gbs*4096*1000/x/4}'
    grep -oE "iteration +[0-9]+/ +${ITERS} \|.*lm loss: [0-9.E+-]+" $log | tail -1 \
      | grep -oE "lm loss: [0-9.E+-]+" | sed "s/^/INKS2DE ${arm} final /"
    if [ "$ITERS" -gt 100 ]; then
      grep -oE "iteration +[0-9]+/ +${ITERS} \|.*lm loss: [0-9.E+-]+" $log \
        | grep -oE "lm loss: [0-9.E+-]+" | grep -oE "[0-9.E+-]+$" | tail -100 \
        | awk -v arm=$arm '{s+=$1; n++} END{if(n) printf "INKS2DE %s tail100 mean=%.4f (n=%d)\n", arm, s/n, n}'
    fi
    # iter-1 loss: bitwise anchor of d1e1kv/d1e1 against d1 (NOT against a0)
    grep -oE "iteration +1/ +${ITERS} \|.*lm loss: [0-9.E+-]+" $log | tail -1 \
      | grep -oE "lm loss: [0-9.E+-]+" | sed "s/^/INKS2DE ${arm} iter1 /"
  else
    echo "INKS2DE $arm INCOMPLETE rc=$rc logged=$n/$ITERS"
  fi
done
echo "INKS2DE DONE iters=$ITERS"
