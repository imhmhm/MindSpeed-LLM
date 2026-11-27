#!/bin/bash
## Alignment smoke for the wisemlops launch path vs the original experiments script.
##
## Only the LAUNCH PATH differs; losses must match EXACTLY (same seed/data/schedule):
##   A) experiments/structure/pretrain_s1v2.sh  MODE=d1t  (torchrun direct, historical runs)
##   B) wisemlops/launch.py + configs/s1v2_d1t_pretrain.yaml (platform adaptor path)
## 50 iters, log-interval 1, no eval / no ckpt saves. Run on idle NPUs only.
set -e
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

## ====== code dir ====== ##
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

MTP_DATASET_HOME=$HOME/work/dataset/huashan_zhh_wulan_pfs        # hf_model + outputs/flags
ML_DATA_HOME=$HOME/work/dataset/warmup_huashan_zhh_wulan_pfs     # ml_data__ailab_slm

ITERS=50
DATA_MIX="[1, 'dclm_top10/dclm_top_0_text', 1, 'siye_zh_edu_4p_combin/all_r13_b9_4plus_v0_text', 1, 'stack_edu/stack_edu_all_text', 0.4, 'megamath/megamath_web_0_text', 0.4, 'megamath/megamath_web_1_text', 0.05, 'data_contamination_strict/exams_zh_clean_text', 0.1, 'data_contamination_strict/siye_exams_zh_new_clean_text', 0.05, 'data_contamination_strict/siye_exams_en_wony_clean_text',]"

echo "=== [A] original script: pretrain_s1v2.sh MODE=d1t ($ITERS iters) ==="
MODE=d1t TRAIN_ITERS=$ITERS LR_WARMUP=1 LOG_INTERVAL=1 EVAL_INTERVAL=1000 SAVE_INTERVAL=1000 \
    RUN_SUFFIX=_align50 MASTER_PORT=60451 \
    bash experiments/structure/pretrain_s1v2.sh > /tmp/s1v2_d1t_align50_a.log 2>&1
echo "A exit=$?"

echo "=== [B] wisemlops launch: configs/s1v2_d1t_pretrain.yaml ($ITERS iters) ==="
python wisemlops/launch.py \
    --config wisemlops/configs/s1v2_d1t_pretrain.yaml \
    mount_dataset_mtp_task=$MTP_DATASET_HOME \
    mount_dataset_ml_data=$ML_DATA_HOME/ml_data \
    data_prefixes_and_weights="$DATA_MIX" \
    copy_data_to_cache=false \
    data-cache-path=$HOME/work/dataset/huashan_zhh_wulan_turbo/structure/runs/data_cache \
    train-iters=$ITERS \
    lr-warmup-iters=1 \
    log-interval=1 \
    eval-interval=1000 \
    eval-iters=20 \
    save-interval=1000 \
    sync_ckpt.enable=false \
    enable_swanlab=false \
    enable_tensorboard=false \
    > /tmp/s1v2_d1t_align50_b.log 2>&1
echo "B exit=$?"

echo "=== [diff] per-iteration lm loss, A vs B ==="
# megatron pads both counters: "iteration     40/   50 |" — spaces after '/' too.
extract() { grep -oE "iteration +[0-9]+/ +${ITERS} .*lm loss: [0-9.E+-]+" "$1" | awk '{loss=$NF; print $2+0, loss}'; }
extract /tmp/s1v2_d1t_align50_a.log > /tmp/align50_a.loss
extract /tmp/s1v2_d1t_align50_b.log > /tmp/align50_b.loss
NA=$(wc -l < /tmp/align50_a.loss); NB=$(wc -l < /tmp/align50_b.loss)
if [ "$NA" -ne "$ITERS" ] || [ "$NB" -ne "$ITERS" ]; then
    echo "ALIGN FAIL — extracted $NA/$NB lines, expected $ITERS (log format or crash?)"
    tail -3 /tmp/s1v2_d1t_align50_a.log; echo ---; tail -3 /tmp/s1v2_d1t_align50_b.log
    exit 1
fi
if diff -q /tmp/align50_a.loss /tmp/align50_b.loss > /dev/null; then
    echo "ALIGN PASS: $NA iterations, losses identical"
    head -3 /tmp/align50_a.loss; echo ...; tail -2 /tmp/align50_a.loss
else
    echo "ALIGN FAIL — first divergences:"
    diff /tmp/align50_a.loss /tmp/align50_b.loss | head -10
    exit 1
fi
