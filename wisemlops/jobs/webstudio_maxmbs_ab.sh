#!/bin/bash
## Max-MBS (fill-HBM) throughput ladder for the s1 (0.28B) and s2 (0.56B) tiers.
## Motivation (11-12(2) audit): short-seq arms at MBS1 are dominated by the
## ~0.7s/iter fixed cost (muon step + allreduce + launch), so the fair number
## is the throughput at the LARGEST MBS that fits HBM at each length. This
## ladder doubles MBS from a known-good start until OOM, then reports every
## successful run; the last line per combo is the fill-HBM point.
##   GBS rule (no grad accumulation): dp4 -> GBS=4*MBS ; cp4 -> GBS=MBS (DP=1).
##   PROTOCOL (user directive 11-12): ladder is ALWAYS r1 (no recompute);
##   recompute is only a fallback when r1 mbs1 itself OOMs (pass
##   ROUND_OVERRIDE=r2 <single mbs>) — r2 above the r1 ceiling cannot gain.
## Usage: bash webstudio_maxmbs_ab.sh <tier:s1|s2> <grp:a0|d1|d2|c1|b1|b1p> <len> <arm:mbs...>
##   arm: dp4 | cp4 | tp4sp | cp8 (8-card full-machine, 11-18(4) GQA selection)
##   e.g. bash webstudio_maxmbs_ab.sh s2 a0 4k dp4 8 16
## Env knobs: ASCEND_RT_VISIBLE_DEVICES (default 4,5,6,7; other group uses
##   0,1,2,3; MA_NUM_GPUS=8 defaults to all 8), MASTER_PORT (default 60498;
##   parallel groups must differ), ROUND_OVERRIDE (r1|r2, beats the built-in
##   round table), KEEP_CKPT=1 (save+keep a final ckpt for param_check),
##   LOSS_COMPUTE_MODE=chunk (chunked CE — dp arms only, unlocks b-series
##   128K+), NUM_QUERY_GROUPS (override kv groups — cp8 GQA8 vs GQA4-repeat
##   A/B; GQA8 arms are declared out-of-iso-param throughput comparisons).
set -u
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

CODE_DIR=/home/ma-user/work/dataset/huashan_zhh_wulan_turbo/github/MindSpeed-LLM
cd $CODE_DIR
export PYTHONPATH=$CODE_DIR:$PYTHONPATH
export MA_NUM_GPUS=${MA_NUM_GPUS:-4}   # resolve_cluster probes physical 8 without this (11-12(2) trap)
if [ "$MA_NUM_GPUS" = 8 ]; then
  export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}  # full-machine cp8 jobs
else
  export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-4,5,6,7}  # two-group 8-card runs pin their half
fi
MASTER_PORT=${MASTER_PORT:-60498}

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

TIER=${1:?s1|s2}
GRP=${2:?a0|d1|c1}
LEN=${3:?len}
ARM=${4:?dp4|cp4}
shift 4
MBS_LIST="$*"

case "$LEN" in
  4k)   SEQ=4096;   ITERS=30; RTO=3600 ;;
  32k)  SEQ=32768;  ITERS=30; RTO=4800 ;;
  64k)  SEQ=65536;  ITERS=30; RTO=5400 ;;
  128k) SEQ=131072; ITERS=30; RTO=7200 ;;
  256k) SEQ=262144; ITERS=30; RTO=9600 ;;
  512k) SEQ=524288; ITERS=30; RTO=14400 ;;
  *) echo "bad len"; exit 2 ;;
esac

# per-tier config + group overrides + the round dictated by prior arms.
# Warmup override is per-tier: s1 yaml carries lr-warmup-iters (1024) and s2
# yaml carries lr-warmup-fraction — mixing in the other key trips megatron's
# "can only specify one" assert, which the first s1 ladder round hit on every
# row (misread as OOM until the traceback was checked).
GRP_EXTRA=()
WARMUP=()
case "$TIER" in
  s1) CONFIG=wisemlops/configs/s1v2_d1_14l_pretrain.yaml
      WARMUP=(lr-warmup-iters=5)
      case "$GRP" in
        d1) : ;;                       # yaml IS d1_14l (ccfcscfcscfcsc, ffn 3456)
        a0) GRP_EXTRA+=(hybrid-layer-pattern=ffffffffffffff) ;;  # 14 x f
        *) echo "bad grp"; exit 2 ;;
      esac ;;
  s2) CONFIG=wisemlops/configs/ailab_slm_0_5b_pretrain.yaml   # BASE ailab_slm (user-authored 11-12); mhclite yaml retired for s2 after 11-12(4)
      WARMUP=(lr-warmup-fraction=0.167)
      case "$GRP" in
        a0) : ;;
        # b/c/d re-derived on the BASE skeleton 11-12 (commit 8dca9463):
        # pattern + conv-ffn live in the per-group yaml; param_check smoke
        # against the a0 anchor (565.24M) still gates each group's ladder.
        c1) CONFIG=wisemlops/configs/ailab_slm_0_5b_c1_pretrain.yaml ;;
        d1) CONFIG=wisemlops/configs/ailab_slm_0_5b_d1_pretrain.yaml ;;
        # d2 (11-13): LFM3-anchored pattern "cc"+fcsc x6+"fc" (15c/7f/6s);
        # d1 stays as the conv-heavy endpoint of the conv-ratio axis.
        d2) CONFIG=wisemlops/configs/ailab_slm_0_5b_d2_pretrain.yaml ;;
        # b1 re-derived on base skeleton 11-12 (ffn 4144, F*=4146.3): GDN hybrid
        # via qwen3_next spec + full-attention-interval; param gate still applies.
        b1) CONFIG=wisemlops/configs/ailab_slm_0_5b_b1_pretrain.yaml ;;
        # b1p (11-17): b1 head-dim reshard 256 -> 128 (8 heads, total linear
        # width kd=vd=h unchanged -> F*=3920 stands, -0.067% vs a0 ckpt).
        # Unlocks the fla-npu fused GDN kernel (910B hard wall K=V=128).
        # Same triton GDN base arm as b1; fla arm joins later.
        b1p) CONFIG=wisemlops/configs/ailab_slm_0_5b_b1p_pretrain.yaml ;;
        *) echo "bad grp"; exit 2 ;;
      esac ;;
  *) echo "bad tier"; exit 2 ;;
esac

# Round policy (user directive 11-12): the ladder itself is ALWAYS r1 (no
# recompute) — that is what "max MBS" means. r2 is a scenario-1 FALLBACK ONLY
# (r1 mbs1 OOMs at this length+arm): run it as an explicit single point via
# ROUND_OVERRIDE=r2. Never ladder r2 above the r1 ceiling — no possible gain.
ROUND=${ROUND_OVERRIDE:-r1}

case "$ARM" in
  cp4|cp8) # halo conv/swa modes require a hybrid_layer_pattern (Mindspeed assert).
       # Halo group set = configs that CARRY a pattern: all s1 (yaml/GRP_EXTRA)
       # and s2 c1/d1/d2. Pattern-less groups — s2 a0 (pure attention) and s2
       # b1/b1p (GDN hybrid via full-attention-interval, no pattern key) — run
       # plain ulysses.
       CP=${ARM#cp}
       if [ "$TIER" = s1 ] || { [ "$TIER" = s2 ] && [ "$GRP" = c1 -o "$GRP" = d1 -o "$GRP" = d2 ]; }; then
         PARALLEL=(context-parallel-size=$CP context-parallel-algo=ulysses_cp_algo cp-conv-mode=halo cp-swa-mode=halo)
       else
         PARALLEL=(context-parallel-size=$CP context-parallel-algo=ulysses_cp_algo)
       fi ;;
  dp4) PARALLEL=(context-parallel-size=1) ;;
  tp4sp) # TP=4 + sequence-parallel (user directive 11-12: theoretically more
         # HBM-efficient than CP at the lengths where cp4 OOMs). dp=1 -> GBS=MBS.
         PARALLEL=(tensor-model-parallel-size=4 sequence-parallel=true context-parallel-size=1) ;;
  *) echo "bad arm"; exit 2 ;;
esac
RC_EXTRA=()
[ "$ROUND" = r2 ] && RC_EXTRA=(recompute-granularity=full recompute-method=uniform recompute-num-layers=1)

# LOSS_COMPUTE_MODE (11-18): flip the CE path for dp-only arms (hard gate
# TP==1 and CP==1 in gpt_model.py) — 'chunk' streams the [S,V] logits peak
# through loss-chunk-size blocks instead of materializing it whole (the
# 31.5GiB b-series 128K wall). Appended after the yaml's loss-compute-mode
# default, argparse last-wins — same mechanism as the r2 flags above.
[ -n "${LOSS_COMPUTE_MODE:-}" ] && GRP_EXTRA+=(loss-compute-mode=$LOSS_COMPUTE_MODE)

# NUM_QUERY_GROUPS (11-18(4)): kv-group override for the cp8 GQA selection A/B
# (GQA8 = kv heads 8 = cp degree, integer shard; GQA4 = repeat path in
# mindspeed ulysses_context_parallel.py:353). GQA8 adds +1.05M/attn-layer
# (kv 4->8, hidden 1024): d1/b1p +1.7%, c1/a0 +5.2% — declared out-of-iso-param,
# throughput-only claim.
[ -n "${NUM_QUERY_GROUPS:-}" ] && GRP_EXTRA+=(num-query-groups=$NUM_QUERY_GROUPS)

# KEEP_CKPT=1: save a final ckpt (iter==ITERS) and keep it — for smoke runs
# feeding param_check. Default: delete only THIS run's ckpt dir (scoped by the
# job_timestamp grepped from the run's own log) — two groups now run in
# parallel on cards 4-7 / 0-3 and a shared glob would race across groups.
SAVE_INTERVAL=1000
[ "${KEEP_CKPT:-0}" = 1 ] && SAVE_INTERVAL=$ITERS

for MBS in $MBS_LIST; do
  if [ "$ARM" = dp4 ]; then GBS=$((4*MBS)); else GBS=$MBS; fi
  ARM_DIR=${ARM}${TAG:+_${TAG}}   # TAG suffixes run dirs (e.g. TAG=halo keeps
  # plain-ulysses and halo A/B runs side by side; empty = legacy naming)
  run_dir=$RUN_ROOT/maxmbs_${TIER}_${GRP}_${ARM_DIR}_${ROUND}_${LEN}_mbs${MBS}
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
      "${WARMUP[@]}" \
      log-interval=1 \
      eval-interval=1000 \
      eval-iters=0 \
      save-interval=$SAVE_INTERVAL \
      sync_ckpt.enable=false \
      enable_swanlab=false \
      enable_tensorboard=false \
      micro-batch-size=$MBS \
      global-batch-size=$GBS \
      "${GRP_EXTRA[@]}" "${PARALLEL[@]}" "${RC_EXTRA[@]}" \
      > >(tee $log) 2>&1
  rc=$?

  n=$(grep -cE "iteration +[0-9]+/ +${ITERS}" $log 2>/dev/null || true)
  if [ "$n" -ge "$ITERS" ]; then
    grep -oE "iteration +[0-9]+/ +${ITERS} \|.*elapsed time per iteration \(ms\): [0-9.]+" $log \
      | awk '{for(i=1;i<=NF;i++) if($i=="(ms):"){ms=$(i+1); it=substr($2,1,index($2,"/")-1)+0; if(it>=10) print ms}}' \
      | sort -n | awk -v gbs=$GBS -v seq=$SEQ -v t=$TIER -v g=$GRP -v arm_dir=$ARM_DIR -v r=$ROUND -v mbs=$MBS -v npu=$MA_NUM_GPUS \
        '{a[NR]=$1} END{if(NR%2) x=a[(NR+1)/2]; else x=(a[NR/2]+a[NR/2+1])/2; printf "MAXMBS %s %s %s_%s mbs=%s gbs=%s med_ms=%.1f tok_per_s_per_npu=%.0f\n", t, g, arm_dir, r, mbs, gbs, x, gbs*seq*1000/x/npu}'
    if [ "${KEEP_CKPT:-0}" != 1 ]; then
      ts=$(grep -oE "job_timestamp: [0-9_]+" $log | tail -1 | awk "{print \$2}")
      if [ -n "$ts" ]; then rm -rf /cache/outputs/ckpt/mcore/webstudio_${ts}* 2>/dev/null
      else echo "  NOTE: no job_timestamp in log — ckpt dir left in place, clean manually"; fi
    fi
  else
    echo "MAXMBS $TIER $GRP ${ARM_DIR}_${ROUND} mbs=$MBS OOM_OR_FAIL(rc=$rc iters=$n)"
    grep -m1 -E "^AssertionError|^RuntimeError" $log 2>/dev/null | sed 's/^/  ROOT: /'
    break   # stop the ladder: larger MBS will not fit either
  fi
done
