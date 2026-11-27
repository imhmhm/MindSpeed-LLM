#!/bin/bash
## ENGINEERING A/B (not structure): the SAME k7 single conv interior, two
## implementations, s1 d1t (7c+3f+2s, 4K dp4):
##   base   aclnn F.conv1d on the transposed view      (production default)
##   flak7  fla-npu fork direct W7 kernel, dim-last     (CONV_SINGLE_IMPL=fla)
## Same structure, same weights layout, same seed -> arms ARE loss-comparable
## (unlike convk_ab.sh's k8/cascade structure arms): fwd/dx bitwise-identical
## at integration level (admission 11-17: 0.0e0/0.0e0 vs fp32, dw 1e-6), so
## the smoke criterion is loss TRACKING, and formal loss diff must stay inside
## bf16 kernel-numerics noise (expect ~=0; dw 1e-6 is the only divergence
## source). Throughput verdict = median ms iters>=10, same extraction as the
## convk ab. Fork unlock: c50cec1d (fn width [2,8]), train-step microbench
## -23% vs aclnn k7; THIS run measures what survives at E2E.
## flak7 arm env: fla-npu ISOLATED env (no site-packages pollution) + the
## purelib embedded OPP must be the FORK build (fla_npu/__init__.py:94
## prepends the embedded opp; release build gates fn width at [2,4] and the
## gsc prewarm fail-fasts at startup, doc conv_k_ab_flanpu_w7.md 1.3).
## Usage: bash webstudio_s1v2_d1t_convk7_flanpu_ab.sh <iters> (30=smoke, 4000=full)
## Env: ASCEND_RT_VISIBLE_DEVICES (default 4,5,6,7), MASTER_PORT (default 60498).
set -u
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

CODE_DIR=/home/ma-user/work/dataset/huashan_zhh_wulan_turbo/github/MindSpeed-LLM
cd $CODE_DIR
export MA_NUM_GPUS=4
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-4,5,6,7}
MASTER_PORT=${MASTER_PORT:-60498}

export HCCL_CONNECT_TIMEOUT=1800
export CPU_AFFINITY_CONF=1
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export NPU_ASD_ENABLE=0
export MIND_SPEED_LOG_LEVEL=ERROR
export USE_OBS=0

FLA_PURELIB=/tmp/flanpu_src/flash_linear_attention_npu_a2-26.10.0.data/purelib
FLA_OPP=/tmp/flanpu_opp/vendors/fla_npu_transformer:/tmp/flanpu_opp

MTP_DATASET_HOME=$HOME/work/dataset/huashan_zhh_wulan_pfs
ML_DATA_HOME=$HOME/work/dataset/warmup_huashan_zhh_wulan_pfs/ml_data
RUN_ROOT=$HOME/work/dataset/huashan_zhh_wulan_turbo/structure/runs

CONFIG=wisemlops/configs/s1v2_d1t_pretrain.yaml

# DATA_MIX (11-16(5) note): exams_zh_en_wony source vanished from pfs (w=0.05
# smallest); removed. GBS*SEQ fixed -> iteration time unaffected; arms share
# seed so cross-arm comparison stays exact.
DATA_MIX="[1, 'dclm_top10/dclm_top_0_text', 1, 'siye_zh_edu_4p_combin/all_r13_b9_4plus_v0_text', 1, 'stack_edu/stack_edu_all_text', 0.4, 'megamath/megamath_web_0_text', 0.4, 'megamath/megamath_web_1_text', 0.05, 'data_contamination_strict/exams_zh_clean_text', 0.1, 'data_contamination_strict/siye_exams_zh_new_clean_text',]"

ITERS=${1:?iters (30=smoke / 4000=full)}
WARMUP=200; [ "$ITERS" -le 100 ] && WARMUP=0
RTO=$((ITERS * 4 + 600))   # ~1.3s/iter worst + startup headroom
SEQ=4096
MBS=6
GBS=24   # dp4: GBS = MBS*4

for arm in base flak7; do
  EXTRA=()   # no structure knobs: identical configs, implementation switch only

  # flak7-only isolated env; base keeps the plain env (and explicitly drops
  # the knobs in case the caller exported them)
  if [ "$arm" = flak7 ]; then
    export PYTHONPATH=$FLA_PURELIB:$CODE_DIR
    export ASCEND_CUSTOM_OPP_PATH=$FLA_OPP
    export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
    export CONV_SINGLE_IMPL=fla
  else
    export PYTHONPATH=$CODE_DIR
    unset ASCEND_CUSTOM_OPP_PATH LD_PRELOAD CONV_SINGLE_IMPL
  fi

  run_dir=$RUN_ROOT/convk7fla_s1v2_d1t_${arm}_4k_i${ITERS}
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
      "${EXTRA[@]}" \
      > >(tee $log) 2>&1
  rc=$?

  n=$(grep -cE "iteration +[0-9]+/ +${ITERS}" $log 2>/dev/null || true)
  if [ "$n" -ge "$ITERS" ]; then
    grep -oE "iteration +[0-9]+/ +${ITERS} \|.*elapsed time per iteration \(ms\): [0-9.]+" $log \
      | awk '{for(i=1;i<=NF;i++) if($i=="(ms):"){ms=$(i+1); it=substr($2,1,index($2,"/")-1)+0; if(it>=10) print ms}}' \
      | sort -n | awk -v arm=$arm -v iters=$ITERS \
        '{a[NR]=$1} END{if(NR%2) x=a[(NR+1)/2]; else x=(a[NR/2]+a[NR/2+1])/2; printf "FLAK7 %s iters=%s med_ms=%.1f tok_per_s_per_npu=%.0f\n", arm, iters, x, 24*4096*1000/x/4}'
    grep -oE "iteration +${ITERS}/ +${ITERS} \|.*lm loss : [0-9.]+" $log | tail -1 \
      | grep -oE "lm loss : [0-9.]+" | sed "s/^/FLAK7 ${arm} final /"
  else
    echo "FLAK7 $arm INCOMPLETE rc=$rc logged=$n/$ITERS"
  fi
  unset EXTRA
done
echo "FLAK7 DONE iters=$ITERS"
