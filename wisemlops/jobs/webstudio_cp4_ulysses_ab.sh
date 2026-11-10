#!/bin/bash
## T-CP1: cp4 ulysses baseline vs dp4 anchor, same tokens/iter (GBS4 x 4K).
##   A (dp4 anchor):  MBS1 GBS4, no CP — production path (sm4 route).
##   B (cp4 ulysses): MBS4 GBS4 + context-parallel-size=4 ulysses_cp_algo —
##     conv layers = full-seq all-gather baseline (_AllGatherSeqForCP),
##     s/f layers = head all2all (UlyssesContextAttention) + per-layer
##     sm4/sm2 hybrid branch (ported section 6).
##   C (cp4 halo):    B + cp-conv-mode=halo cp-swa-mode=halo — conv layers
##     fetch only the left neighbor's last k-1 tokens, s layers skip the
##     head all2all entirely (all 16 heads on the local shard, band halo
##     of W rows on K/V); f layers unchanged (all2all). Exact math, but a
##     different kernel decomposition than B, so the gate is a small iter1
##     loss diff (not bitwise) + a steady mean inside the rerun noise band.
## Exactness is pinned offline by test_cp_conv_gather.py / test_cp_halo.py
## (exchange layers) and test_hybrid_swa.py T1/T2 (kernel + branch
## contracts); here the gate is per-iter loss alignment.
## Usage: bash webstudio_cp4_ulysses_ab.sh a|b|c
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

ITERS=50
ARM=${1:-a}
LOG=/tmp/cp4_ulysses_ab_${ARM}.log

EXTRA=()
if [ "$ARM" = "b" ]; then
    EXTRA=(context-parallel-size=4 context-parallel-algo=ulysses_cp_algo micro-batch-size=4 global-batch-size=4)
elif [ "$ARM" = "c" ]; then
    EXTRA=(context-parallel-size=4 context-parallel-algo=ulysses_cp_algo \
           cp-conv-mode=halo cp-swa-mode=halo micro-batch-size=4 global-batch-size=4)
else
    EXTRA=(micro-batch-size=1 global-batch-size=4)
fi

MASTER_PORT=60481 timeout 3000 python wisemlops/launch.py \
    --config wisemlops/configs/s1v2_d1_14l_pretrain.yaml \
    mount_dataset_mtp_task=$MTP_DATASET_HOME \
    mount_dataset_ml_data=$ML_DATA_HOME \
    data_prefixes_and_weights="$DATA_MIX" \
    copy_data_to_cache=false \
    data-cache-path=$RUN_ROOT/data_cache \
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
    > >(tee $LOG) 2>&1
echo "exit=$? arm=$ARM iters_done=$(grep -cE "iteration +[0-9]+/ +${ITERS}" $LOG)"
