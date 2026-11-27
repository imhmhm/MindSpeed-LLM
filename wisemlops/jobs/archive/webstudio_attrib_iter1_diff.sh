#!/bin/bash
## Attribute the iter1 A-vs-B constant diff (5.7e-4, rel 5.06e-5) to ENV vs ARGV.
## Evidence so far (11-06): 829/829 effective args equal modulo 4 path/format
## diffs; data indices + tokenizer bitwise equal; torchrun launcher flags equal.
## Remaining candidates: launch.py's env additions, or the rendered argv itself.
##
##   E1: A's argv  + B's env additions, bash exec   -> flips to B? env cause
##   E2: B's exact rendered argv + A's env, bash exec -> equals B? argv cause
## Reference iter1 (bitwise stable per path, 11-05 smoke):
##   A  = A2 = 1.127230E+01
##   B  = B2 = 1.127287E+01
set -e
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

ITERS=50
DATA_MIX="[1, 'dclm_top10/dclm_top_0_text', 1, 'siye_zh_edu_4p_combin/all_r13_b9_4plus_v0_text', 1, 'stack_edu/stack_edu_all_text', 0.4, 'megamath/megamath_web_0_text', 0.4, 'megamath/megamath_web_1_text', 0.05, 'data_contamination_strict/exams_zh_clean_text', 0.1, 'data_contamination_strict/siye_exams_zh_new_clean_text', 0.05, 'data_contamination_strict/siye_exams_en_wony_clean_text',]"

echo "=== [E1] A argv + B env additions (resolve_cluster set) ==="
if grep -qE "iteration +1/ +50" /tmp/s1v2_d1t_attrib_e1.log 2>/dev/null; then
    echo "E1 SKIP(done: /tmp/s1v2_d1t_attrib_e1.log has iter1)"
else
CUDA_DEVICE_MAX_CONNECTIONS=1 NNODES=1 NODE_RANK=0 NPUS_PER_NODE=4 WORLD_SIZE=4 \
MASTER_ADDR=localhost MASTER_PORT=60462 MOX_VERSION_LOGGED=1 \
MODE=d1t TRAIN_ITERS=$ITERS LR_WARMUP=1 LOG_INTERVAL=1 EVAL_INTERVAL=1000 SAVE_INTERVAL=1000 \
RUN_SUFFIX=_attrib_e1 \
bash experiments/structure/pretrain_s1v2.sh > /tmp/s1v2_d1t_attrib_e1.log 2>&1
echo "E1 exit=$?"
fi

echo "=== [E2] B rendered argv, direct bash exec (no python layer, A env) ==="
rm -f /tmp/rendered_b.cmd
python /tmp/render_launch_cmd.py \
    --config wisemlops/configs/s1v2_d1t_pretrain.yaml \
    mount_dataset_mtp_task=$MTP_DATASET_HOME \
    mount_dataset_ml_data=$ML_DATA_HOME \
    data_prefixes_and_weights="$DATA_MIX" \
    copy_data_to_cache=false \
    data-cache-path=$RUN_ROOT/data_cache \
    train-iters=$ITERS \
    lr-warmup-iters=1 \
    log-interval=1 \
    eval-interval=1000 \
    eval-iters=20 \
    save-interval=1000 \
    sync_ckpt.enable=false \
    enable_swanlab=false \
    enable_tensorboard=false > /tmp/render_e2.log 2>&1
if [ ! -s /tmp/rendered_b.cmd ]; then
    echo "RENDER FAILED:"; tail -20 /tmp/render_e2.log; exit 1
fi
bash -c "$(cat /tmp/rendered_b.cmd)" > /tmp/s1v2_d1t_attrib_e2.log 2>&1
echo "E2 exit=$?"

echo "=== verdict ==="
for t in e1 e2; do
    loss=$(grep -oE "iteration +1/ +${ITERS} .*lm loss: [0-9.E+-]+" /tmp/s1v2_d1t_attrib_$t.log 2>/dev/null | head -1 | grep -oE "[0-9.E+-]+$" || true)
    echo "$t iter1 lm loss = ${loss:-EXTRACT_FAILED}"
done
echo "ref: A=A2=1.127230E+01   B=B2=1.127287E+01"
echo "E1==B -> env cause; E1==A -> env exonerated"
echo "E2==B -> argv cause;  E2==A -> argv exonerated (-> python layer)"
