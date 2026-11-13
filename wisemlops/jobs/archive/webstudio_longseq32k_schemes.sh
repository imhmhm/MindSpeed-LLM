#!/bin/bash
## Long-sequence (32K) throughput scheme matrix for d1_14l on 4x 910B.
## User priority: ulysses CP > TP > ring CP. All schemes hold tokens/iter at
## GBS 4 x 32768 = 131,072 so ms/iter (and tok/s/NPU) compare directly.
##   dp4      TP1 CP1  DP4  MBS 1   (each rank 1 seq x 32K tokens)
##   cp4_uly  TP1 CP4  DP1  MBS 4   (ulysses_cp_algo; rank 4 shards x 8K)
##   tp4      TP4 CP1  DP1  MBS 4   (heads 16/4, kv 4/4=1 per rank)
##   cp4_ring TP1 CP4  DP1  MBS 4   (default megatron_cp_algo; may be unsupported
##                                   with transformer-impl local -> record & move on)
## 30 iters, no eval / no save (also dodges the muon+torch_dist save hang).
## Caveat to record: conv k7 layers run on the CP shard without halo exchange ->
## boundary tokens differ (timing valid, quality NOT comparable under CP).
set -u
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

CODE_DIR=/home/ma-user/work/dataset/huashan_zhh_wulan_turbo/github/MindSpeed-LLM
cd $CODE_DIR
export PYTHONPATH=$CODE_DIR:$PYTHONPATH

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

DATA_MIX="[1, 'dclm_top10/dclm_top_0_text', 1, 'siye_zh_edu_4p_combin/all_r13_b9_4plus_v0_text', 1, 'stack_edu/stack_edu_all_text', 0.4, 'megamath/megamath_web_0_text', 0.4, 'megamath/megamath_web_1_text', 0.05, 'data_contamination_strict/exams_zh_clean_text', 0.1, 'data_contamination_strict/siye_exams_zh_new_clean_text', 0.05, 'data_contamination_strict/siye_exams_en_wony_clean_text',]"

SEQ=32768
ITERS=30
GBS=4

STATUS=$RUN_ROOT/longseq32k_status.txt
: > $STATUS

# tag        extra parallelism overrides (mbs per scheme)
SCHEMES=(
  "dp4      micro-batch-size=1"
  "cp4_uly  micro-batch-size=4 context-parallel-size=4 context-parallel-algo=ulysses_cp_algo"
  "tp4      micro-batch-size=4 tensor-model-parallel-size=4"
  "cp4_ring micro-batch-size=4 context-parallel-size=4"
)

PORT=60481
for entry in "${SCHEMES[@]}"; do
  set -- $entry
  tag=$1; shift; extra="$*"
  run_dir=$RUN_ROOT/longseq32k_d1_14l_${tag}
  log=$run_dir/train.log
  mkdir -p $run_dir
  echo "=== [$tag] extra: $extra ==="
  MASTER_PORT=$PORT timeout 2400 python wisemlops/launch.py \
      --config wisemlops/configs/s1v2_d1_14l_pretrain.yaml \
      mount_dataset_mtp_task=$MTP_DATASET_HOME \
      mount_dataset_ml_data=$ML_DATA_HOME \
      data_prefixes_and_weights="$DATA_MIX" \
      copy_data_to_cache=false \
      data-cache-path=$RUN_ROOT/data_cache \
      seq-length=$SEQ \
      max-position-embeddings=$SEQ \
      global-batch-size=$GBS \
      train-iters=$ITERS \
      lr-warmup-iters=5 \
      log-interval=1 \
      eval-interval=1000 \
      eval-iters=0 \
      save-interval=1000 \
      sync_ckpt.enable=false \
      enable_swanlab=false \
      enable_tensorboard=false \
      $extra \
      > >(tee $log) 2>&1
  rc=$?
  # completion + timing extraction (iters 10..30 median, skip warmup spikes)
  n=$(grep -cE "iteration +[0-9]+/ +${ITERS}" $log 2>/dev/null || true)
  if [ "$n" -ge "$ITERS" ]; then
    grep -oE "iteration +[0-9]+/ +${ITERS} \|.*elapsed time per iteration \(ms\): [0-9.]+" $log \
      | awk -v it=$ITERS '{for(i=1;i<=NF;i++) if($i=="(ms):"){ms=$(i+1); n=substr($2,1,index($2,"/")-1)+0; if(n>=10) print ms}}' \
      | sort -n | awk '{a[NR]=$1} END{if(NR%2) m=a[(NR+1)/2]; else m=(a[NR/2]+a[NR/2+1])/2; printf "  %s clean_med_ms=%.1f tok_per_s_per_npu=%.0f\n", "'$tag'", m, '$GBS*SEQ'*1000/m/4}'
    echo "$tag OK" >> $STATUS
  else
    echo "$tag FAIL(rc=$rc iters=$n) — tail:" >> $STATUS
    tail -6 $log | sed 's/^/    /' >> $STATUS
  fi
  tail -3 $STATUS
  PORT=$((PORT + 1))
done
echo "=== longseq32k scheme matrix done ==="
cat $STATUS
