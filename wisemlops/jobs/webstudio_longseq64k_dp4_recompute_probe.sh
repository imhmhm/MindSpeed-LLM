#!/bin/bash
## Re-measure the 32K dp4 scheme after the s-layer kernel switch
## (sm4+compressed band vs sm0+explicit [S,S] band mask). Same protocol as
## webstudio_longseq32k_schemes.sh dp4: 30 iters, tokens/iter GBS4*32768,
## median ms/iter over iters 10..30. Reference before the switch:
## clean_med=1191.3 ms/iter = 27,506 tok/s/NPU.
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

SEQ=65536
ITERS=30
GBS=4

run_dir=$RUN_ROOT/longseq32k_d1_14l_dp4_sm4_64k_rc
log=$run_dir/train.log
mkdir -p $run_dir

MASTER_PORT=60493 timeout 2400 python wisemlops/launch.py \
    --config wisemlops/configs/s1v2_d1_14l_pretrain.yaml \
    mount_dataset_mtp_task=$MTP_DATASET_HOME \
    mount_dataset_ml_data=$ML_DATA_HOME \
    data_prefixes_and_weights="$DATA_MIX" \
    copy_data_to_cache=false \
    data-cache-path=$RUN_ROOT/data_cache \
    seq-length=$SEQ \
    max-position-embeddings=$SEQ \
    global-batch-size=$GBS \
    micro-batch-size=1 recompute-granularity=full recompute-method=uniform recompute-num-layers=1 \
    train-iters=$ITERS \
    lr-warmup-iters=5 \
    log-interval=1 \
    eval-interval=1000 \
    eval-iters=0 \
    save-interval=1000 \
    sync_ckpt.enable=false \
    enable_swanlab=false \
    enable_tensorboard=false \
    > >(tee $log) 2>&1
rc=$?

n=$(grep -cE "iteration +[0-9]+/ +${ITERS}" $log 2>/dev/null || true)
if [ "$n" -ge "$ITERS" ]; then
  grep -oE "iteration +[0-9]+/ +${ITERS} \|.*elapsed time per iteration \(ms\): [0-9.]+" $log \
    | awk -v it=$ITERS '{for(i=1;i<=NF;i++) if($i=="(ms):"){ms=$(i+1); n=substr($2,1,index($2,"/")-1)+0; if(n>=10) print ms}}' \
    | sort -n | awk -v gbs=$GBS -v seq=$SEQ '{a[NR]=$1} END{if(NR%2) m=a[(NR+1)/2]; else m=(a[NR/2]+a[NR/2+1])/2; printf "dp4_sm4 clean_med_ms=%.1f tok_per_s_per_npu=%.0f  (ref pre-switch: 1191.3 ms / 27506)\n", m, gbs*seq*1000/m/4}'
else
  echo "dp4_sm4 FAIL(rc=$rc iters=$n) — tail:"; tail -6 $log
fi
