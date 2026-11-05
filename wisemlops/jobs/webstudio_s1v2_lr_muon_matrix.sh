#!/bin/bash
## s1-v2 lr/Muon short-horizon matrix (12 runs x 4000 iters), wisemlops launch path.
##
## Structures: d1t (best tri-hybrid) / c2_swa3to1 (pure-SWA winner) / b1_gdn2to1 (GDN)
## Arms per structure (schedule re-anchored at 4000 iters, warmup 200, min-lr=lr/10):
##   lr3e4   AdamW @3e-4  (schedule-matched anchor, NOT comparable to the 20400-iter run)
##   lr1e4   AdamW @1e-4
##   lr6e4   AdamW @6e-4
##   muon3e4 Muon  @3e-4  (MindSpeed backport: 2D->Muon, scalar/embed->adam; same --lr)
##
## Prereq: wisemlops/jobs/webstudio_smoke_align_structure_s1v2_d1t.sh ALIGN PASS.
## Serial single-job occupancy of all 4 NPUs; a failed run is recorded and skipped.
## Logs: structure/runs/s1v2_<mode>_<tag>/train.log (tee of launch stdout).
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

ITERS=4000
WARMUP=200
EVAL_EVERY=500

# tag   cfg-suffix        extra overrides
ARMS=(
  "lr3e4   s1v2_d1t_pretrain          lr=3e-4 min-lr=3e-5"
  "lr1e4   s1v2_d1t_pretrain          lr=1e-4 min-lr=1e-5"
  "lr6e4   s1v2_d1t_pretrain          lr=6e-4 min-lr=6e-5"
  "muon3e4 s1v2_d1t_pretrain          optimizer=muon lr=3e-4 min-lr=3e-5"
  "lr3e4   s1v2_c2_swa3to1_pretrain   lr=3e-4 min-lr=3e-5"
  "lr1e4   s1v2_c2_swa3to1_pretrain   lr=1e-4 min-lr=1e-5"
  "lr6e4   s1v2_c2_swa3to1_pretrain   lr=6e-4 min-lr=6e-5"
  "muon3e4 s1v2_c2_swa3to1_pretrain   optimizer=muon lr=3e-4 min-lr=3e-5"
  "lr3e4   s1v2_b1_gdn2to1_pretrain   lr=3e-4 min-lr=3e-5"
  "lr1e4   s1v2_b1_gdn2to1_pretrain   lr=1e-4 min-lr=1e-5"
  "lr6e4   s1v2_b1_gdn2to1_pretrain   lr=6e-4 min-lr=6e-5"
  "muon3e4 s1v2_b1_gdn2to1_pretrain   optimizer=muon lr=3e-4 min-lr=3e-5"
)

PORT=60461
STATUS=$RUN_ROOT/lr_muon_matrix_status.txt
: > $STATUS

i=0
for entry in "${ARMS[@]}"; do
  i=$((i + 1))
  set -- $entry
  tag=$1; cfg=$2; shift 2; extra_overrides="$*"
  mode_cfg=wisemlops/configs/${cfg}.yaml
  mode=$(echo $cfg | sed 's/^s1v2_//; s/_pretrain$//')   # d1t | c2_swa3to1 | b1_gdn2to1
  run_dir=$RUN_ROOT/s1v2_${mode}_${tag}_4k
  log=$run_dir/train.log

  if [ -f $run_dir/.done ]; then
    echo "$i $mode $tag SKIP(done)" >> $STATUS
    continue
  fi
  mkdir -p $run_dir
  echo "=== [$i/12] $mode $tag -> $log ==="
  MASTER_PORT=$PORT python wisemlops/launch.py --config $mode_cfg \
      mount_dataset_mtp_task=$MTP_DATASET_HOME \
      mount_dataset_ml_data=$ML_DATA_HOME \
      data_prefixes_and_weights="$DATA_MIX" \
      copy_data_to_cache=false \
      data-cache-path=$RUN_ROOT/data_cache \
      train-iters=$ITERS \
      lr-warmup-iters=$WARMUP \
      eval-interval=$EVAL_EVERY \
      eval-iters=20 \
      save-interval=$ITERS \
      log-interval=10 \
      sync_ckpt.enable=false \
      enable_swanlab=false \
      enable_tensorboard=false \
      $extra_overrides \
      > >(tee $log) 2>&1
  rc=$?
  if [ $rc -eq 0 ] && grep -qE "iteration +$ITERS/ +$ITERS \|" $log; then
    touch $run_dir/.done
    echo "$i $mode $tag OK" >> $STATUS
  else
    echo "$i $mode $tag FAIL(rc=$rc)" >> $STATUS
  fi
  PORT=$((PORT + 1))
done

echo "=== matrix complete: $(grep -c OK $STATUS) OK / $(grep -c FAIL $STATUS) FAIL ==="
cat $STATUS
