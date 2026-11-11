#!/bin/bash
## 128K four-card ceiling probe + GQA head-count ablation.
##   Scheme: cp4 ulysses + conv/swa halo (the 64K winner, 29,007 tok/s/NPU).
##   After the ulysses all2all each rank computes FULL-sequence attention on
##   1/4 of the heads — with GQA 16:4 that is 4Q+1KV per rank (a single KV
##   head per rank), with GQA 16:8 it is 4Q+2KV. Question 1: can GQA4 train
##   128K on 4 cards at all (kernel S-tiling + HBM)? Question 2: does GQA8
##   (more KV heads per rank) *improve* 128K throughput despite KV activation
##   doubling? A 64K g8 arm separates "GQA8 helps per-rank head parallelism"
##   from "128K-specific".
##   Arms: g4|g8 (=num-query-groups 4|8), rounds r1 (recompute off) / r2
##   (full/uniform/1 — same two-round fairness discipline as 64K).
##   Note: g8 on d1_14l adds +6.3M attn params (+2.25%, over the ±1% quality
##   iso-param budget) — throughput-only comparison, not a quality claim.
## Usage: bash webstudio_longseq128k_ab.sh <g4|g8> <r1|r2> [64k]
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

GQA=${1:-g4}
ROUND=${2:-r1}
LEN=${3:-128k}
case "$LEN" in
  128k) SEQ=131072 ;;
  256k) SEQ=262144 ;;
  64k)  SEQ=65536 ;;
  *) echo "bad len $LEN"; exit 2 ;;
esac
ITERS=30
GBS=4
MBS=1

EXTRA=(micro-batch-size=$MBS global-batch-size=$GBS
       context-parallel-size=4 context-parallel-algo=ulysses_cp_algo
       cp-conv-mode=halo cp-swa-mode=halo)
case "$GQA" in
  g4) : ;;
  g2) EXTRA+=(num-query-groups=2) ;;
  g8) EXTRA+=(num-query-groups=8) ;;
  *) echo "bad gqa $GQA"; exit 2 ;;
esac
case "$ROUND" in
  r2) EXTRA+=(recompute-granularity=full recompute-method=uniform recompute-num-layers=1) ;;
  r1) : ;;
  *) echo "bad round $ROUND"; exit 2 ;;
esac

run_dir=$RUN_ROOT/longseq${LEN}_cp4_${GQA}_${ROUND}
log=$run_dir/train.log
mkdir -p $run_dir

MASTER_PORT=60495 timeout 3600 python wisemlops/launch.py \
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
    | sort -n | awk -v gbs=$GBS -v seq=$SEQ -v g=$GQA -v r=$ROUND '{a[NR]=$1} END{if(NR%2) m=a[(NR+1)/2]; else m=(a[NR/2]+a[NR/2+1])/2; printf "ab128k_%s_%s@%dk clean_med_ms=%.1f tok_per_s_per_npu=%.0f\n", g, r, seq/1024, m, gbs*seq*1000/m/4}'
  i1=$(grep -oE "iteration +1/ +${ITERS} .*lm loss: [0-9.E+-]+" $log | grep -oE "lm loss: [0-9.E+-]+" | head -1 | cut -d' ' -f3)
  tail=$(grep -oE "lm loss: [0-9.E+-]+" $log | awk 'NR>=21 && NR<=30 {gsub("lm loss: ","");s+=$1;n++} END{printf "%.4f", s/n}')
  echo "ab128k_${GQA}_${ROUND}@${LEN} iter1_loss=${i1} tail_mean=${tail}"
else
  echo "ab128k_${GQA}_${ROUND}@${LEN} FAIL(rc=$rc iters=$n) — tail:"
  tail -8 $log
  grep -iE "out of memory|oom|161001|not support|invalid" $log | head -3
fi
