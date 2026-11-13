#!/bin/bash
## T-TP1: TP4+SP smoke & throughput for the hybrid stack (ccfcscfcscfcsc).
##   Arm tp4sp:      tensor-model-parallel-size=4 + --sequence-parallel,
##                   no CP. f/s layers + MLP go through the native Megatron
##                   TP+SP path (col ag / row rs); conv layers are the new
##                   duplicated-weight branch (no TP comm) with the k-1 halo
##                   fetched from the TP-group left neighbor (SP shards the
##                   sequence in TP-rank order — same contract as CP).
##   Arm dp4:        MBS1 GBS4 anchor (production path, no TP/SP/CP).
## Gate: iter1 loss may differ from dp4 by kernel-decomposition noise only
## (ag/rs + head-split kernels); steady tail mean must sit in the rerun
## noise band. Exactness of the conv duplicated+halo branch is pinned by
## test_cp_halo.py T-H1 (group-agnostic exchange math).
## Usage: bash webstudio_tp4sp_ab.sh tp4sp|dp4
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
GBS=4
SEQ=4096
ARM=${1:-tp4sp}
LOG=/tmp/tp4sp_ab_${ARM}.log

EXTRA=()
if [ "$ARM" = "tp4sp" ]; then
    EXTRA=(tensor-model-parallel-size=4 sequence-parallel=true \
           micro-batch-size=4 global-batch-size=4 \
           cp-conv-mode=halo)
else
    EXTRA=(micro-batch-size=1 global-batch-size=4)
fi

MASTER_PORT=60492 timeout 3000 python wisemlops/launch.py \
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
rc=$?

n=$(grep -cE "iteration +[0-9]+/ +${ITERS}" $LOG 2>/dev/null || true)
if [ "$n" -ge "$ITERS" ]; then
    grep -oE "iteration +[0-9]+/ +${ITERS} \|.*elapsed time per iteration \(ms\): [0-9.]+" $LOG \
      | awk -v it=$ITERS '{for(i=1;i<=NF;i++) if($i=="(ms):"){ms=$(i+1); n=substr($2,1,index($2,"/")-1)+0; if(n>=10) print ms}}' \
      | sort -n | awk -v gbs=$GBS -v seq=$SEQ -v arm=$ARM '{a[NR]=$1} END{if(NR%2) m=a[(NR+1)/2]; else m=(a[NR/2]+a[NR/2+1])/2; printf "tp4sp_4K arm=%s clean_med_ms=%.1f tok_per_s_per_npu=%.0f\n", arm, m, gbs*seq*1000/m/4}'
    i1=$(grep -oE "iteration +1/ +${ITERS} .*lm loss: [0-9.E+-]+" $LOG | grep -oE "lm loss: [0-9.E+-]+" | head -1 | cut -d' ' -f3)
    tail=$(grep -oE "lm loss: [0-9.E+-]+" $LOG | awk 'NR>=40 && NR<=50 {gsub("lm loss: ","");s+=$1;n++} END{printf "%.4f", s/n}')
    echo "tp4sp_4K arm=${ARM} iter1_loss=${i1} tail_mean=${tail}"
else
    echo "tp4sp_4K arm=${ARM} FAIL(rc=$rc iters=$n) — tail:"; tail -15 $LOG
fi
