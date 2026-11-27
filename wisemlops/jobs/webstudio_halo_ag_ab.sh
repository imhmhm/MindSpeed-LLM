#!/bin/bash
## HALO_COMM_MODE A/B at the recorded 32K cp4-halo baseline point:
## d1_14l, SEQ 32768, GBS 4, MBS 2 (longseq32k_d1_14l_cp4_halo:
## 967.2ms median, 16,940 tok/s/NPU, 2026-11-10).
##   p2p arm: blocking send/recv per shift (production default)
##   ag  arm: all-gather of tail slabs (commit f84f0c07)
## Expectation from docs/halo_overlap_survey.md: 54 shifts x (361-145)us
## ~= 11.7ms/iter -> ~955ms -> ~+1.2% tok/s/NPU.
## Gate: iter-by-iter lm loss IDENTICAL between arms (bitwise-equal comm
## payload, same kernels down-stream) — equivalence, not a noise band.
## 30 iters, no eval / no save. Cards 4-7, sequential arms, port 60498.
set -u
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

CODE_DIR=/home/ma-user/work/dataset/huashan_zhh_wulan_turbo/github/MindSpeed-LLM
cd $CODE_DIR
export PYTHONPATH=$CODE_DIR:$PYTHONPATH

export MA_NUM_GPUS=4
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7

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
# NOTE 2026-11-16: exams_zh_en_wony_clean_text (w=0.05, smallest source) is
# gone from the pfs mount -> dropped from the mix. GBS*SEQ is fixed, so
# per-iter time is unaffected; the p2p/ag arms still share seed+data, which
# is what the bitwise loss gate needs.

SEQ=32768
ITERS=30
GBS=4
MBS=2

for MODE in p2p ag; do
  export HALO_COMM_MODE=$MODE
  run_dir=$RUN_ROOT/longseq32k_d1_14l_cp4_halo_comm_$MODE
  log=$run_dir/train.log
  mkdir -p $run_dir
  echo "=== arm HALO_COMM_MODE=$MODE -> $run_dir ==="
  MASTER_PORT=60498 timeout 2400 python wisemlops/launch.py \
      --config wisemlops/configs/s1v2_d1_14l_pretrain.yaml \
      mount_dataset_mtp_task=$MTP_DATASET_HOME \
      mount_dataset_ml_data=$ML_DATA_HOME \
      data_prefixes_and_weights="$DATA_MIX" \
      copy_data_to_cache=true \
      data-cache-path=$RUN_ROOT/data_cache \
      seq-length=$SEQ \
      max-position-embeddings=$SEQ \
      global-batch-size=$GBS \
      micro-batch-size=$MBS \
      context-parallel-size=4 \
      context-parallel-algo=ulysses_cp_algo \
      cp-conv-mode=halo \
      cp-swa-mode=halo \
      train-iters=$ITERS \
      lr-warmup-iters=5 \
      log-interval=1 \
      eval-interval=1000 \
      eval-iters=0 \
      save-interval=1000 \
      sync_ckpt.enable=false \
      enable_swanlab=false \
      enable_tensorboard=false \
      > >(tee $log) 2>&1
  rc=$?
  n=$(grep -cE "iteration +[0-9]+/ +${ITERS}" $log 2>/dev/null || true)
  if [ "$n" -ge "$ITERS" ]; then
    grep -oE "iteration +[0-9]+/ +${ITERS} \|.*elapsed time per iteration \(ms\): [0-9.]+" $log \
      | awk -v it=$ITERS '{for(i=1;i<=NF;i++) if($i=="(ms):"){ms=$(i+1); n=substr($2,1,index($2,"/")-1)+0; if(n>=10) print ms}}' \
      | sort -n | awk -v tag=$MODE -v tps="$GBS*SEQ*1000/4" '{a[NR]=$1} END{if(NR%2) m=a[(NR+1)/2]; else m=(a[NR/2]+a[NR/2+1])/2; printf "  %s clean_med_ms=%.1f tok_per_s_per_npu=%.0f\n", tag, m, tps/m}'
  else
    echo "  $MODE FAIL(rc=$rc iters=$n) — tail:"
    tail -6 $log | sed 's/^/    /'
  fi
  unset HALO_COMM_MODE
done

echo "=== loss equivalence gate (iter-by-iter, expect 0 diff) ==="
for MODE in p2p ag; do
  grep -oE "lm loss: [0-9.E+-]+" $RUN_ROOT/longseq32k_d1_14l_cp4_halo_comm_$MODE/train.log \
    | awk '{print $3}' > /tmp/halo_${MODE}_loss.txt
done
if [ ! -s /tmp/halo_p2p_loss.txt ] || [ ! -s /tmp/halo_ag_loss.txt ]; then
  echo "  loss gate INVALID (empty loss trace — an arm crashed before iter 1)"
elif diff -q /tmp/halo_p2p_loss.txt /tmp/halo_ag_loss.txt > /dev/null; then
  echo "  loss IDENTICAL ($(wc -l < /tmp/halo_p2p_loss.txt) iters) -> ag arm admitted"
else
  echo "  loss DIFFERS:"
  paste /tmp/halo_p2p_loss.txt /tmp/halo_ag_loss.txt | awk '{d=$1-$2; if(d!=0) printf "    iter %d: p2p %s ag %s (d=%.3e)\n", NR, $1, $2, d}' | head -10
  echo "  n_diff=$(paste /tmp/halo_p2p_loss.txt /tmp/halo_ag_loss.txt | awk '$1!=$2' | wc -l)/$ITERS"
fi
echo "=== halo comm A/B done ==="
