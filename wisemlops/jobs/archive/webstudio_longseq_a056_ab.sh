#!/bin/bash
## 0.56B-tier (production v2 skeleton) a0 baseline length sweep on 4 cards.
## a0@0.56B = production ailab_slm mhclite config AS-IS: 28L/h1024/ffn4096,
## GQA16:4@128, scale-emb32, MHC hyper-connection (attn/mlp slots), muon-legacy,
## tied vocab 64512 — its token mixers are ALL dense GQA attention, so it is
## the dense baseline of this tier; b/c/d variants (later) keep this exact
## skeleton and swap only mixer layout, MHC on for every arm.
## Protocol mirrors the 0.28B matrix: MBS1 GBS4 (32K cp4 arm MBS4 like the
## d-group 32K protocol), 30 iters, two-round recompute discipline
## (r1 all-off "who fits" / r2 all full,uniform,1). Tokens/s/NPU training.
## Usage: bash webstudio_longseq_a056_ab.sh <4k|32k|64k|128k|256k> <dp4|cp4> [r1|r2]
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

LEN=${1:-4k}
ARM=${2:-dp4}
ROUND=${3:-r1}
GBS=4
ITERS=30

case "$LEN" in
  4k)   SEQ=4096;   MBS=1 ;;
  32k)  SEQ=32768;  MBS=1; [ "$ARM" = cp4 ] && MBS=4 ;;  # d-group 32K protocol
  64k)  SEQ=65536;  MBS=1 ;;
  128k) SEQ=131072; MBS=1 ;;
  256k) SEQ=262144; MBS=1 ;;
  *) echo "bad len $LEN"; exit 2 ;;
esac

EXTRA=(micro-batch-size=$MBS global-batch-size=$GBS)
case "$ARM" in
  cp4) EXTRA+=(context-parallel-size=4 context-parallel-algo=ulysses_cp_algo) ;;
  dp4) EXTRA+=(context-parallel-size=1) ;;
  *) echo "bad arm $ARM"; exit 2 ;;
esac
case "$ROUND" in
  r2) EXTRA+=(recompute-granularity=full recompute-method=uniform recompute-num-layers=1) ;;
  r1) : ;;
  *) echo "bad round $ROUND"; exit 2 ;;
esac

run_dir=$RUN_ROOT/longseq${LEN}_a056_${ARM}_${ROUND}
log=$run_dir/train.log
mkdir -p $run_dir

MASTER_PORT=60496 timeout 9600 python wisemlops/launch.py \
    --config wisemlops/configs/ailab_slm_mhclite_0_5b_pretrain.yaml \
    mount_dataset_mtp_task=$MTP_DATASET_HOME \
    mount_dataset_ml_data=$ML_DATA_HOME \
    data_prefixes_and_weights="$DATA_MIX" \
    copy_data_to_cache=false \
    data-cache-path=$RUN_ROOT/data_cache \
    seq-length=$SEQ \
    max-position-embeddings=$SEQ \
    train-iters=$ITERS \
    lr-warmup-fraction=0.167 \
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
    | sort -n | awk -v gbs=$GBS -v seq=$SEQ -v arm=$ARM -v r=$ROUND '{a[NR]=$1} END{if(NR%2) m=a[(NR+1)/2]; else m=(a[NR/2]+a[NR/2+1])/2; printf "a056_%s_%s@%dk clean_med_ms=%.1f tok_per_s_per_npu=%.0f\n", arm, r, seq/1024, m, gbs*seq*1000/m/4}'
  i1=$(grep -oE "iteration +1/ +${ITERS} .*lm loss: [0-9.E+-]+" $log | grep -oE "lm loss: [0-9.E+-]+" | head -1 | cut -d' ' -f3)
  tail=$(grep -oE "lm loss: [0-9.E+-]+" $log | awk 'NR>=21 && NR<=30 {gsub("lm loss: ","");s+=$1;n++} END{printf "%.4f", s/n}')
  echo "a056_${ARM}_${ROUND}@${LEN} iter1_loss=${i1} tail_mean=${tail}"
else
  echo "a056_${ARM}_${ROUND}@${LEN} FAIL(rc=$rc iters=$n) — tail:"
  tail -8 $log
  grep -iE "out of memory|Tried to allocate|not support|assert" $log | head -2
fi
