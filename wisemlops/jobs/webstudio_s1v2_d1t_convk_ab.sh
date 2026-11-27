#!/bin/bash
## conv-kernel structure arms on s1 d1t (7c+3f+2s, tri-hybrid best, 4K dp4):
##   base    d1t as-is                     (k7 single, aclnn)
##   k8      --conv-kernel-size 8           (k8 single, aclnn)   — params control
##   cascade --conv-cascade k4k4            (k4k4 two-stage, fla-npu isolated env)
## Same seed/data/iters/warmup; loss curves compare ACROSS arms (structure arms:
## NOT bitwise-comparable — k8/cascade change the conv kernel parameterization;
## initial loss differs slightly by design). Throughput = median ms iters>=10,
## same extraction as the maxmbs ladder. iso-param: k8/cascade each +7H*7layers
## = +7168 (+0.003%, param_check 11-16(6) band).
## NOTE cascade arm needs the fla-npu ISOLATED env (no site-packages pollution):
##   PYTHONPATH prepend wheel purelib + ASCEND_CUSTOM_OPP_PATH=/tmp/flanpu_opp
##   + LD_PRELOAD conda libstdc++ (GLIBCXX_3.4.29). The eager fla_npu import in
##   gated_short_conv_attention.py (11-16) makes a misconfigured env fail fast.
## Usage: bash webstudio_s1v2_d1t_convk_ab.sh <iters>   (30 = smoke, 4000 = full)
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

for arm in base k8 cascade; do
  EXTRA=()
  case $arm in
    base)    : ;;
    k8)      EXTRA+=(conv-kernel-size=8) ;;
    cascade) EXTRA+=(conv-cascade=k4k4) ;;
  esac

  # cascade-only isolated env; other arms keep the plain env (and explicitly
  # drop the knobs in case the caller exported them)
  if [ "$arm" = cascade ]; then
    export PYTHONPATH=$FLA_PURELIB:$CODE_DIR
    export ASCEND_CUSTOM_OPP_PATH=$FLA_OPP
    export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
    export CONV_CASCADE_IMPL=fla
  else
    export PYTHONPATH=$CODE_DIR
    unset ASCEND_CUSTOM_OPP_PATH LD_PRELOAD CONV_CASCADE_IMPL
  fi

  run_dir=$RUN_ROOT/convk_s1v2_d1t_${arm}_4k_i${ITERS}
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
        '{a[NR]=$1} END{if(NR%2) x=a[(NR+1)/2]; else x=(a[NR/2]+a[NR/2+1])/2; printf "CONVK %s iters=%s med_ms=%.1f tok_per_s_per_npu=%.0f\n", arm, iters, x, 24*4096*1000/x/4}'
    grep -oE "iteration +${ITERS}/ +${ITERS} \|.*lm loss : [0-9.]+" $log | tail -1 \
      | grep -oE "lm loss : [0-9.]+" | sed "s/^/CONVK ${arm} final /"
    ts=$(grep -oE "job_timestamp: [0-9_]+" $log | tail -1 | awk "{print \$2}")
    [ -n "$ts" ] && rm -rf /cache/outputs/ckpt/mcore/webstudio_${ts}* 2>/dev/null
  else
    echo "CONVK $arm FAIL(rc=$rc iters=$n/$ITERS)"
    grep -m1 -E "^AssertionError|^RuntimeError|EZ1008|561002" $log 2>/dev/null | sed 's/^/  ROOT: /'
  fi
done
