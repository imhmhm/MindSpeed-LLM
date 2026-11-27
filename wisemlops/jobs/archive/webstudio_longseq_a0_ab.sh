#!/bin/bash
## a0 dense-GQA baseline through the SAME 14L skeleton every d-group
## long-sequence/parallelism ablation ran on (s1v2_d1_14l_pretrain.yaml),
## with --hybrid-layer-pattern overridden to 14 x 'f' (pure attention, no
## conv / swa layers) — layout is then the ONLY difference vs d1_14l
## (ccfcscfcscfcsc), so the a0-vs-d1 gap at each length/sharding is the
## structural throughput effect the whole experiment matrix references.
##   Arms: dp4 (anchor) / cp4 (ulysses; a0 has no conv layer, so no
##         cp-conv-mode applies).
##   Usage:
##     bash webstudio_longseq_a0_ab.sh 32k dp4          (MBS4 GBS4 — matches
##         the d-group 32K protocol: dp4 anchor 913.7 ms, cp4 halo 961.4)
##     bash webstudio_longseq_a0_ab.sh 64k dp4|cp4 r1|r2 (MBS1 GBS4 — matches
##         webstudio_longseq64k_ab.sh two-round recompute discipline:
##         r1 all-off / r2 all full,uniform,1)
## Gate: iter1 in the normal range, tail mean in the local rerun band; the
## math itself is the production a0 path (unchanged kernels), no new code.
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

LEN=${1:-32k}
ARM=${2:-dp4}
ROUND=${3:-r1}

case "$LEN" in
  32k) SEQ=32768; GBS=4; ITERS=30; ROUND=   # d-group 32K protocol:
       # dp4 ran MBS1 GBS4 (anchor 913.7 ms), cp4 ran MBS4 GBS4 (DP=1).
       case "$ARM" in cp4) MBS=4 ;; dp4) MBS=1 ;; esac ;;
  64k) SEQ=65536; MBS=1; GBS=4; ITERS=30 ;;
  256k) SEQ=262144; MBS=1; GBS=4; ITERS=30 ;;
  *) echo "bad len $LEN"; exit 2 ;;
esac

EXTRA=(micro-batch-size=$MBS global-batch-size=$GBS
       hybrid-layer-pattern=ffffffffffffff)              # 14 x f = pure GQA
case "$ARM" in
  cp4) EXTRA+=(context-parallel-size=4 context-parallel-algo=ulysses_cp_algo) ;;
  dp4) : ;;
  *) echo "bad arm $ARM"; exit 2 ;;
esac
case "$ROUND" in
  r2) { [ "$LEN" = 64k ] || [ "$LEN" = 256k ]; } && EXTRA+=(recompute-granularity=full recompute-method=uniform recompute-num-layers=1) ;;
  r1|'') : ;;
  *) echo "bad round $ROUND"; exit 2 ;;
esac

run_dir=$RUN_ROOT/longseq${LEN}_a0_${ARM}${ROUND:+_${ROUND}}
log=$run_dir/train.log
mkdir -p $run_dir

MASTER_PORT=60494 timeout 3600 python wisemlops/launch.py \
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
    | sort -n | awk -v gbs=$GBS -v seq=$SEQ -v arm=$ARM -v r=$ROUND '{a[NR]=$1} END{if(NR%2) m=a[(NR+1)/2]; else m=(a[NR/2]+a[NR/2+1])/2; printf "a0_%s%s clean_med_ms=%.1f tok_per_s_per_npu=%.0f\n", arm, r, m, gbs*seq*1000/m/4}'
  i1=$(grep -oE "iteration +1/ +${ITERS} .*lm loss: [0-9.E+-]+" $log | grep -oE "lm loss: [0-9.E+-]+" | head -1 | cut -d' ' -f3)
  tail=$(grep -oE "lm loss: [0-9.E+-]+" $log | awk 'NR>=21 && NR<=30 {gsub("lm loss: ","");s+=$1;n++} END{printf "%.4f", s/n}')
  p=$(grep -oE "parameters in transformer block in billions: +[0-9.]+" $log | grep -oE "[0-9.]+$" | head -1)
  echo "a0_${ARM}${ROUND:+_${ROUND}}@${LEN} iter1_loss=${i1} tail_mean=${tail} block_params_B=${p}"
else
  echo "a0_${ARM}${ROUND:+_${ROUND}}@${LEN} FAIL(rc=$rc iters=$n) — tail:"
  tail -8 $log
  grep -iE "out of memory|oom" $log | head -2
fi
