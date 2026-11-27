#!/bin/bash
## s2 e-group (inkling SConv-in-attention) FULL-DATA cloud pretrain A/B.
## Template: wisemlops/jobs/archive/mtp_pretrain_ailab_slm_mhc_0_5b.sh (the
## proven cloud pretrain job: pfs mount, production recipe).
##
## Experiment direction (docs/inkling2_sconv_survey_ab.md §8, local 4000it
## screen 2026-11-20/21): e1kv (+0.0191 tail100 @ -8.2% tok/s) and e1 (+0.0283
## @ -16.8%) cleared the pre-registered net-benefit bars by 3.8x/2.8x — this
## round is the 终审 on FULL data at the production recipe: gain persistence
## under convergence-scale training (cosine tail), zero-init passthrough
## re-anchored on the cloud stack (iter1 must match across arms bitwise).
## a0 anchor runs the identical recipe — same-day-same-image comparability.
##
## PREREQUISITE (hard): the cloud image's /opt/huawei/schedule-train/algorithm
## MindSpeed-LLM must contain commit 01a2b5dd (branch zhanghengheng/dev_
## structure, PUSHED) — it carries inkling_sconv feature/spec/module + the
## a0/e1/e1kv AND d1/d1e1kv/d1e1 configs (01a2b5dd adds the hybrid guard +
## d×e arms; 88075987 was the e-only base). Without it the configs 404 at launch.
##
## Usage (cloud job shell):   bash mtp_pretrain_s2_e_inkling_ab.sh
##   ARMS  (default "a0 e1kv e1")  submit one arm per job with ARMS=e1kv etc.
##         d×e arms (11-24/25 local screen: d1e1 Pareto-improves a0 on BOTH
##         axes, +0.0451 tail100 @ +3.5% tok/s) are ready here: ARMS="d1 d1e1kv
##         d1e1" — recommended terminal set: a0 d1 d1e1kv d1e1 (e-on-a0 arms
##         only if you want the cross-stack interaction re-anchored same-day).
##   ITERS (default 25000 = production; ckpts every 2000 let you read the
##         persistence curve early and stop when convinced)
set -e
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

## ====== code dir ====== ##
MTP_CODE_DIR=/cache/algorithm
cp -r /opt/huawei/schedule-train/algorithm/MindSpeed-LLM $MTP_CODE_DIR
cd $MTP_CODE_DIR
export PYTHONPATH=$MTP_CODE_DIR:$PYTHONPATH

export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050

export USE_OBS=0
MTP_DATASET_HOME="/opt/huawei/dataset/huashan_zhh_wulan_pfs"
export MIND_SPEED_LOG_LEVEL=ERROR
export SCONV_RECOMPUTE=1          ## e-group record tier (local parity)

ITERS=${ITERS:-25000}
ARMS=${ARMS:-"a0 e1kv e1"}

## full-data production blend (archived mtp_pretrain verbatim: the local
## subset + siye_exams_en_wony, zh_new at production 0.05 weight)
DATA_MIX="[1, 'dclm_top10/dclm_top_0_text', 1, 'siye_zh_edu_4p_combin/all_r13_b9_4plus_v0_text', 1, 'stack_edu/stack_edu_all_text', 0.4, 'megamath/megamath_web_0_text', 0.4, 'megamath/megamath_web_1_text', 0.05, 'data_contamination_strict/exams_zh_clean_text', 0.1, 'data_contamination_strict/siye_exams_zh_new_clean_text', 0.05, 'data_contamination_strict/siye_exams_en_wony_clean_text',]"

for arm in $ARMS; do
  case $arm in
    a0)    CONFIG=wisemlops/configs/ailab_slm_0_5b_pretrain.yaml ;;
    e1)    CONFIG=wisemlops/configs/ailab_slm_0_5b_e1_pretrain.yaml ;;
    e1kv)  CONFIG=wisemlops/configs/ailab_slm_0_5b_e1kv_pretrain.yaml ;;
    d1)    CONFIG=wisemlops/configs/ailab_slm_0_5b_d1_pretrain.yaml ;;
    d1e1kv) CONFIG=wisemlops/configs/ailab_slm_0_5b_d1e1kv_pretrain.yaml ;;
    d1e1)  CONFIG=wisemlops/configs/ailab_slm_0_5b_d1e1_pretrain.yaml ;;
    *)     echo "unknown arm '$arm' (a0|e1|e1kv|d1|d1e1kv|d1e1)"; exit 1 ;;
  esac

  log=/cache/inks2_cloud_${arm}_i${ITERS}.log
  python wisemlops/launch.py \
      --config $CONFIG \
      mount_dataset_mtp_task=$MTP_DATASET_HOME \
      mount_dataset_ml_data=$MTP_DATASET_HOME/ml_data \
      data_prefixes_and_weights="$DATA_MIX" \
      tensor-model-parallel-size=1 \
      pipeline-model-parallel-size=1 \
      context-parallel-size=1 \
      seq-length=4096 \
      micro-batch-size=2 \
      global-batch-size=1024 \
      lr=2e-3 \
      min-lr=5e-5 \
      train-iters=$ITERS \
      save-interval=2000 \
      rotary-base=100000 \
      sync_ckpt.enable=true \
      enable_swanlab=true \
      enable_tensorboard=true \
      swanlab-mode="local" \
      > >(tee $log) 2>&1 || { echo "INKS2-CLOUD $arm FAILED see $log"; exit 1; }

  ## per-arm summary: median iter time (it>=10) with per-NPU tok/s (world size
  ## grepped from the log — node count is the platform's choice, not ours),
  ## tail-100 loss mean, iter-1 loss (bitwise anchor across arms), final loss
  WS=$(grep -m1 -oE "WORLD_SIZE = [0-9]+" $log | grep -oE "[0-9]+$" || true)
  grep -oE "iteration +[0-9]+/ +${ITERS} \|.*elapsed time per iteration \(ms\): [0-9.]+" $log \
    | awk '{for(i=1;i<=NF;i++) if($i=="(ms):"){ms=$(i+1); it=substr($2,1,index($2,"/")-1)+0; if(it>=10) print ms}}' \
    | sort -n | awk -v arm=$arm -v gbs=1024 -v ws="${WS:-0}" \
      '{a[NR]=$1} END{if(NR%2) x=a[(NR+1)/2]; else x=(a[NR/2]+a[NR/2+1])/2; if(ws>0) printf "INKS2-CLOUD %s iters=%s med_ms=%.1f tok_per_s_per_npu=%.0f (ws=%d)\n", arm, "'$ITERS'", x, gbs*4096*1000/x/ws, ws; else printf "INKS2-CLOUD %s iters=%s med_ms=%.1f (world size not grepped)\n", arm, "'$ITERS'", x}' || true
  grep -oE "iteration +[0-9]+/ +${ITERS} \|.*lm loss: [0-9.E+-]+" $log | tail -1 \
    | grep -oE "lm loss: [0-9.E+-]+" | sed "s/^/INKS2-CLOUD ${arm} final /" || true
  grep -oE "iteration +[0-9]+/ +${ITERS} \|.*lm loss: [0-9.E+-]+" $log \
    | grep -oE "lm loss: [0-9.E+-]+" | grep -oE "[0-9.E+-]+$" | tail -100 \
    | awk -v arm=$arm '{s+=$1; n++} END{if(n) printf "INKS2-CLOUD %s tail100 mean=%.4f (n=%d)\n", arm, s/n, n}' || true
  grep -oE "iteration +1/ +${ITERS} \|.*lm loss: [0-9.E+-]+" $log | tail -1 \
    | grep -oE "lm loss: [0-9.E+-]+" | sed "s/^/INKS2-CLOUD ${arm} iter1 /" || true
done
echo "INKS2-CLOUD DONE iters=$ITERS arms='$ARMS'"
