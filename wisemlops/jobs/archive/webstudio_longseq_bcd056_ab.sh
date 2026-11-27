#!/bin/bash
## 0.56B-tier b/c/d length-throughput on 4 cards, against the a0 baseline
## (production mhclite v2, 11-11(5): 4K 5121 dp4 / 32K 5704 dp4-r2 5175 cp4-r2 /
##  64K 4722 cp4-r1 / 128K 2155 cp4-r2 / 256K cp4-r2 pending).
## Same skeleton (28L/h1024/ffn4096/GQA16:4@128/scale-emb32/muon/tied 64512) —
## arms swap ONLY the mixer layout, ports of the 0.28B winners:
##   c1  SWA 3:1  — 21 swa(W1024)+7 full, [s,s,s,f]x7, mask-variant (params==a0)
##   d1  LFM3     — [ccfcsc]x4+ccfc = 19c(k7)+5f+4s(W256), conv-ffn 5120
##       (0.28B: 3456->4480 i.e. +1024; the +delta depends only on h=1024 mixer
##        gap, carried over to the 4096 skeleton; param_check on smoke)
##   b1  GDN 2:1  — qwen3_next spec, full-attention-interval 3 (~19 GDN+9 full),
##       FFN 4288 (0.28B value). NOTE: qwen3_next has NO MHC slot — this arm
##       drops MHC (skeleton drift declared; throughput datapoint for the O(S)
##       class, quality round needs MHC wiring or an explicit waiver).
## Protocol identical to a056: MBS1 GBS4 (32K cp4 MBS4), 30 iters, r1 all-off /
## r2 full,uniform,1. Usage:
##   bash webstudio_longseq_bcd056_ab.sh <c1|d1|b1> <4k|32k|64k|128k|256k> <dp4|cp4> [r1|r2]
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

GRP=${1:-d1}
LEN=${2:-64k}
ARM=${3:-cp4}
ROUND=${4:-r1}
GBS=4
ITERS=30

case "$LEN" in
  4k)   SEQ=4096;   MBS=1 ;;
  32k)  SEQ=32768;  MBS=1; [ "$ARM" = cp4 ] && MBS=4 ;;
  64k)  SEQ=65536;  MBS=1 ;;
  128k) SEQ=131072; MBS=1 ;;
  256k) SEQ=262144; MBS=1 ;;
  *) echo "bad len $LEN"; exit 2 ;;
esac

# group overrides on top of the production mhclite skeleton
GRP_EXTRA=()
case "$GRP" in
  c1) GRP_EXTRA=(sliding-window=1024
                 hybrid-layer-pattern=sssfsssfsssfsssfsssfsssfsssf) ;;
  d1) GRP_EXTRA=(sliding-window=256
                 hybrid-layer-pattern=ccfcscccfcscccfcscccfcscccfc
                 conv-kernel-size=7
                 conv-ffn-hidden-size=5120) ;;
  b1) GRP_EXTRA=(entry=pretrain_gpt.py
                 "spec=[mindspeed_llm.tasks.models.spec.qwen3_next_spec,layer_spec]"
                 enable-mhc=false hc-mult=1
                 num-query-groups=2 full-attention-interval=3
                 mamba-d-conv=4 mamba-expand=1
                 linear-key-head-dim=256 linear-num-key-heads=4
                 linear-value-head-dim=256 linear-num-value-heads=4
                 partial-rotary-factor=0.25 rotary-base=10000
                 mamba-chunk-size=64 use-triton-gdn=true
                 no-enable-linear-qkv=true
                 loss-compute-mode=default loss-chunk-size=1024
                 ffn-hidden-size=4288) ;;
  *) echo "bad group $GRP"; exit 2 ;;
esac

EXTRA=(micro-batch-size=$MBS global-batch-size=$GBS "${GRP_EXTRA[@]}")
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

run_dir=$RUN_ROOT/longseq${LEN}_${GRP}_${ARM}_${ROUND}
log=$run_dir/train.log
mkdir -p $run_dir

MASTER_PORT=60497 timeout 9600 python wisemlops/launch.py \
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
    | awk '{for(i=1;i<=NF;i++) if($i=="(ms):"){ms=$(i+1); n=substr($2,1,index($2,"/")-1)+0; if(n>=10) print ms}}' \
    | sort -n | awk -v gbs=$GBS -v seq=$SEQ -v g=$GRP -v arm=$ARM -v r=$ROUND '{a[NR]=$1} END{if(NR%2) m=a[(NR+1)/2]; else m=(a[NR/2]+a[NR/2+1])/2; printf "%s_%s_%s@%dk clean_med_ms=%.1f tok_per_s_per_npu=%.0f\n", g, arm, r, seq/1024, m, gbs*seq*1000/m/4}'
  i1=$(grep -oE "iteration +1/ +${ITERS} .*lm loss: [0-9.E+-]+" $log | grep -oE "lm loss: [0-9.E+-]+" | head -1 | cut -d' ' -f3)
  tail=$(grep -oE "lm loss: [0-9.E+-]+" $log | awk 'NR>=21 && NR<=30 {gsub("lm loss: ","");s+=$1;n++} END{printf "%.4f", s/n}')
  p=$(grep -oE "parameters in most loaded shard in billions: +[0-9.]+" $log | grep -oE "[0-9.]+$" | head -1)
  echo "${GRP}_${ARM}_${ROUND}@${LEN} iter1_loss=${i1} tail_mean=${tail} shard_params_B=${p}"
else
  echo "${GRP}_${ARM}_${ROUND}@${LEN} FAIL(rc=$rc iters=$n) — tail:"
  tail -6 $log
  grep -iE "out of memory|Tried to allocate|not support|assert|Error" $log | grep -viE "RuntimeWarning|modelopt" | head -3
fi
