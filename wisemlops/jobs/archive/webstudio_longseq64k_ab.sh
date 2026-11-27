#!/bin/bash
## 64K ablation across the three sharding schemes, two-round recompute
## discipline (2026-11-10 ruling: recompute/chunked-CE are separate
## dimensions — every arm either all-on or all-off; recompute is the
## length-ceiling unlock, not a free throughput knob).
##   Round r1: recompute OFF on ALL arms — the deliverable is *who can run
##             64K without it* (dp4 is expected to OOM: the 7.9GB logits
##             wall + ~56GB activations have no dp-level cure; cp4 halves
##             neither; tp4sp quarters both).
##   Round r2: recompute full/uniform/1 on ALL arms — throughput compare
##             under the identical activation-saving regime.
##   Arms: dp4   (anchor, MBS1 GBS4)
##         cp4   (ulysses + conv/swa halo, MBS1 GBS4)
##         tp4sp (TP4+SP + conv halo,    MBS1 GBS4)
##   Uniform MBS1 GBS4 everywhere: same global tokens/iter (4x65536) and the
##   same 4-micro-step grad-accumulation structure, so no arm gets a
##   micro-batching advantage.
## Gate: iter1 small deterministic diff per arm's comm decomposition; tail
## mean within the 50-iter rerun band (tp4sp self-band 0.20 @4K).
## Usage: bash webstudio_longseq64k_ab.sh <dp4|cp4|tp4sp> [r1|r2]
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

SEQ=65536
ITERS=30
GBS=4
MBS=1
ARM=${1:-tp4sp}
ROUND=${2:-r1}
MBS=${3:-$MBS}   # tp4sp MBS4 arm: SP splits the sequence 4x, so MBS4's
                 # footprint ~= cp4's MBS1 while folding the 4 accumulation
                 # micro-steps into one — TP+SP's home turf at 64K.

EXTRA=(micro-batch-size=$MBS global-batch-size=$GBS)
case "$ARM" in
  cp4)   EXTRA+=(context-parallel-size=4 context-parallel-algo=ulysses_cp_algo
                cp-conv-mode=halo cp-swa-mode=halo) ;;
  tp4sp) EXTRA+=(tensor-model-parallel-size=4 sequence-parallel=true cp-conv-mode=halo) ;;
  dp4)   : ;;
  *) echo "bad arm $ARM"; exit 2 ;;
esac
case "$ROUND" in
  r2) EXTRA+=(recompute-granularity=full recompute-method=uniform recompute-num-layers=1) ;;
  r1) : ;;
  *) echo "bad round $ROUND"; exit 2 ;;
esac

run_dir=$RUN_ROOT/longseq64k_${ARM}_${ROUND}
[ "$MBS" != 1 ] && run_dir=${run_dir}_mbs${MBS}
log=$run_dir/train.log
mkdir -p $run_dir

MASTER_PORT=60493 timeout 2400 python wisemlops/launch.py \
    --config wisemlops/configs/s1v2_d1_14l_pretrain.yaml \
    mount_dataset_mtp_task=$MTP_DATASET_HOME \
    mount_dataset_ml_data=$ML_DATA_HOME \
    data_prefixes_and_weights="$DATA_MIX" \
    copy_data_to_cache=false \
    data-cache-path=$RUN_ROOT/data_cache \
    seq-length=$SEQ \
    max-position-embeddings=$SEQ \
    train-iters=$ITERS \
    lr-warmup-iters=5 \
    log-interval=1 \
    eval-interval=1000 \
    eval-iters=0 \
    save-interval=1000 \
    sync_ckpt.enable=false \
    enable_swanlab=false \
    enable_tensorboard=false \
    "${EXTRA[@]}" \
    > >(tee $log) 2>&1
rc=$?

n=$(grep -cE "iteration +[0-9]+/ +${ITERS}" $log 2>/dev/null || true)
if [ "$n" -ge "$ITERS" ]; then
  grep -oE "iteration +[0-9]+/ +${ITERS} \|.*elapsed time per iteration \(ms\): [0-9.]+" $log \
    | awk -v it=$ITERS '{for(i=1;i<=NF;i++) if($i=="(ms):"){ms=$(i+1); n=substr($2,1,index($2,"/")-1)+0; if(n>=10) print ms}}' \
    | sort -n | awk -v gbs=$GBS -v seq=$SEQ -v arm=$ARM -v r=$ROUND '{a[NR]=$1} END{if(NR%2) m=a[(NR+1)/2]; else m=(a[NR/2]+a[NR/2+1])/2; printf "ab64k_%s_%s clean_med_ms=%.1f tok_per_s_per_npu=%.0f\n", arm, r, m, gbs*seq*1000/m/4}'
  i1=$(grep -oE "iteration +1/ +${ITERS} .*lm loss: [0-9.E+-]+" $log | grep -oE "lm loss: [0-9.E+-]+" | head -1 | cut -d' ' -f3)
  tail=$(grep -oE "lm loss: [0-9.E+-]+" $log | awk 'NR>=21 && NR<=30 {gsub("lm loss: ","");s+=$1;n++} END{printf "%.4f", s/n}')
  echo "ab64k_${ARM}_${ROUND} iter1_loss=${i1} tail_mean=${tail}"
else
  echo "ab64k_${ARM}_${ROUND} FAIL(rc=$rc iters=$n) — tail:"
  tail -8 $log
  grep -ciE "out of memory|oom|ERROR" $log >/dev/null 2>&1 && \
    grep -iE "out of memory|oom" $log | head -2
fi
