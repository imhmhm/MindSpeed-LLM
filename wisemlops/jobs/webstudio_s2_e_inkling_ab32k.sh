#!/bin/bash
## s2 e-group inkling sconv A/B — 32K single-point overhead probe.
## Companion to webstudio_s2_e_inkling_ab.sh (the 4K formal tier): same three
## arms (a0/e1/e1kv), but SEQ=32768 MBS=1 GBS=4 (the s2 32K record tier,
## a0 = 17,585 tok/s/NPU dp4 r1) and an RTO scaled to the measured 32K
## per-iter (~18-21s, the 4K formula ITERS*8+600 would kill it mid-startup).
## Purpose: net-benefit rule [2] — does the per-conv overhead ratio shrink as
## the sequence grows (compute per conv launch rises O(T) while the launch
## cost stays flat)? loss-compute-mode=chunk on ALL arms: at 32K the fp32
## logits CE spike is 32768*64512*4B ~ 8.4 GiB/rank (vs 1.05 GiB at 4K) and
## mbs1 OOMs without it (2026-11-20 first attempt: a0 died at iter 3) — the
## standard long-seq engineering lever, uniform across arms.
## Usage: bash webstudio_s2_e_inkling_ab32k.sh <iters>  (default 30)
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
WARMUP=0
RTO=$((ITERS * 40 + 1500))   # 32K mbs1 per-iter ~18-21s + ~7-10min startup
SEQ=${SEQ:-32768}
MBS=${MBS:-1}
GBS=${GBS:-4}   # dp4: GBS = MBS*4

ARMS=${ARMS:-"a0 e1 e1kv"}
for arm in $ARMS; do
  case $arm in
    a0)   CONFIG=wisemlops/configs/ailab_slm_0_5b_pretrain.yaml;    EXTRA=() ;;
    e1)   CONFIG=wisemlops/configs/ailab_slm_0_5b_e1_pretrain.yaml;   EXTRA=() ;;
    e1kv) CONFIG=wisemlops/configs/ailab_slm_0_5b_e1kv_pretrain.yaml; EXTRA=() ;;
  esac

  run_dir=$RUN_ROOT/inks2_${arm}_32k_i${ITERS}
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
      lr-warmup-iters=$WARMUP \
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
      loss-compute-mode=chunk \
      "${EXTRA[@]}" \
      > >(tee $log) 2>&1
  rc=$?

  n=$(grep -cE "iteration +[0-9]+/ +${ITERS}" $log 2>/dev/null || true)
  if [ "$n" -ge "$ITERS" ]; then
    grep -oE "iteration +[0-9]+/ +${ITERS} \|.*elapsed time per iteration \(ms\): [0-9.]+" $log \
      | awk '{for(i=1;i<=NF;i++) if($i=="(ms):"){ms=$(i+1); it=substr($2,1,index($2,"/")-1)+0; if(it>=10) print ms}}' \
      | sort -n | awk -v arm=$arm -v iters=$ITERS -v gbs=$GBS -v seq=$SEQ \
        '{a[NR]=$1} END{if(NR%2) x=a[(NR+1)/2]; else x=(a[NR/2]+a[NR/2+1])/2; printf "INKS2-32K %s iters=%s med_ms=%.1f tok_per_s_per_npu=%.0f\n", arm, iters, x, gbs*seq*1000/x/4}'
    grep -oE "iteration +[0-9]+/ +${ITERS} \|.*lm loss: [0-9.E+-]+" $log | tail -1 \
      | grep -oE "lm loss: [0-9.E+-]+" | sed "s/^/INKS2-32K ${arm} final /"
  else
    echo "INKS2-32K $arm INCOMPLETE rc=$rc logged=$n/$ITERS"
  fi
done
echo "INKS2-32K DONE iters=$ITERS"
