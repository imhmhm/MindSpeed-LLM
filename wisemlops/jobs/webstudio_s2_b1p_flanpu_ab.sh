#!/bin/bash
## fla-npu fused GDN on the s2 0.56B b1p arm (b1 head-dim reshard 256->128,
## 8h@128, F*=3920 unchanged; unlocked FOR this kernel — 910B fused-GDN hard
## walls K=V=128/chunk64/BF16, survey: structure/docs/fla_npu_gdn_survey.md).
##   base   triton chunk GDN (MindSpeed use-triton-gdn path)   = b1p anchor arm
##   fla    GDN_IMPL=fla fused AscendC kernel (3.3x microbench)
## Pure engineering swap: same math/weights -> loss must track base within
## bf16 kernel-numerics noise (unlike b1p-vs-b1, a structure comparison).
## Isolated env for the fla arm (PYTHONPATH purelib + custom OPP + LD_PRELOAD,
## same three variables as the d1/d2 conv A/B); the GDN prewarm/self-check at
## the pretrain_gpt.py import-chain tail fail-fasts a silent stale-vendor
## hijack (o rel ~1.0) on all ranks before step 1.
## Usage: bash webstudio_s2_b1p_flanpu_ab.sh [iters]   (default 30; MBS env
##   selects the ladder point — default 8, set to the anchor's fill point)
## Env: ASCEND_RT_VISIBLE_DEVICES (default 4,5,6,7), MASTER_PORT (default 60498), MBS.
set -u
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

CODE_DIR=/home/ma-user/work/dataset/huashan_zhh_wulan_turbo/github/MindSpeed-LLM
cd $CODE_DIR
export MA_NUM_GPUS=4
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-4,5,6,7}
MASTER_PORT=${MASTER_PORT:-60498}

export HCCL_CONNECT_TIMEOUT=1800
export CPU_AFFINITY_CONF=1
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export NPU_ASD_ENABLE=0
export MIND_SPEED_LOG_LEVEL=ERROR
export USE_OBS=0

FLA_PURELIB=/tmp/flanpu_src/flash_linear_attention_npu_a2-26.10.0.data/purelib
FLA_OPP=/tmp/flanpu_opp/vendors/fla_npu_transformer:/tmp/flanpu_opp

MTP_DATASET_HOME=$HOME/work/dataset/huashan_zhh_wulan_pfs
ML_DATA_HOME=$HOME/work/dataset/warmup_huashan_zhh_wulan_pfs/ml_data
RUN_ROOT=$HOME/work/dataset/huashan_zhh_wulan_turbo/structure/runs

# DATA_MIX: same mix as the s1 convk abs / s2 d1d2 flanpu abs (11-16(5) note)
DATA_MIX="[1, 'dclm_top10/dclm_top_0_text', 1, 'siye_zh_edu_4p_combin/all_r13_b9_4plus_v0_text', 1, 'stack_edu/stack_edu_all_text', 0.4, 'megamath/megamath_web_0_text', 0.4, 'megamath/megamath_web_1_text', 0.05, 'data_contamination_strict/exams_zh_clean_text', 0.1, 'data_contamination_strict/siye_exams_zh_new_clean_text', 0.05, 'data_contamination_strict/siye_exams_en_wony_clean_text',]"

ITERS=${1:-30}
WARMUP=200; [ "$ITERS" -le 100 ] && WARMUP=0
RTO=$((ITERS * 8 + 600))
SEQ=4096
MBS=${MBS:-8}
GBS=$((4*MBS))   # dp4: GBS = MBS*4
CONFIG=wisemlops/configs/ailab_slm_0_5b_b1p_pretrain.yaml

for arm in base fla; do
    if [ "$arm" = base ]; then
      export PYTHONPATH=$CODE_DIR
      unset ASCEND_CUSTOM_OPP_PATH LD_PRELOAD GDN_IMPL
    else
      export PYTHONPATH=$FLA_PURELIB:$CODE_DIR
      export ASCEND_CUSTOM_OPP_PATH=$FLA_OPP
      export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
      export GDN_IMPL=fla
    fi

    run_dir=$RUN_ROOT/flas2_b1p_${arm}_4k_mbs${MBS}_i${ITERS}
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
        lr-warmup-iters=$WARMUP \
        log-interval=1 \
        eval-interval=100000 \
        eval-iters=0 \
        save-interval=$ITERS \
        sync_ckpt.enable=false \
        enable_swanlab=false \
        enable_tensorboard=false \
        micro-batch-size=$MBS \
        global-batch-size=$GBS \
        context-parallel-size=1 \
        > >(tee $log) 2>&1
    rc=$?

    n=$(grep -cE "iteration +[0-9]+/ +${ITERS}" $log 2>/dev/null || true)
    if [ "$n" -ge "$ITERS" ]; then
      grep -oE "iteration +[0-9]+/ +${ITERS} \|.*elapsed time per iteration \(ms\): [0-9.]+" $log \
        | awk '{for(i=1;i<=NF;i++) if($i=="(ms):"){ms=$(i+1); it=substr($2,1,index($2,"/")-1)+0; if(it>=10) print ms}}' \
        | sort -n | awk -v arm=$arm -v iters=$ITERS -v mbs=$MBS \
          '{a[NR]=$1} END{if(NR%2) x=a[(NR+1)/2]; else x=(a[NR/2]+a[NR/2+1])/2; printf "FLAS2 b1p %s iters=%s med_ms=%.1f tok_per_s_per_npu=%.0f\n", arm, iters, x, 4*mbs*4096*1000/x/4}'
      grep -oE "iteration +${ITERS}/ +${ITERS} \|.*lm loss: [0-9.E+-]+" $log | tail -1 \
        | grep -oE "lm loss: [0-9.E+-]+" | sed "s/^/FLAS2 b1p ${arm} final /"
    else
      echo "FLAS2 b1p $arm INCOMPLETE rc=$rc logged=$n/$ITERS"
    fi
done
echo "FLAS2 b1p DONE iters=$ITERS mbs=$MBS"
