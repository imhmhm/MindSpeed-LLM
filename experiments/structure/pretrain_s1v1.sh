#!/bin/bash
# 0.2-0.3B dense structure comparison on Ascend 910B (4x NPU, DP=4)
#
# Usage:  MODE=<a0|a1_swa|b1_gdn2to1|b2_gdn6to1> [TRAIN_ITERS=...] bash pretrain_340m.sh
#   a0        dense GQA full attention (baseline, qwen3 spec)
#   a1_swa    a0 + sliding window 1024 (Ascend FA sparse_mode=4)
#   b1_gdn2to1  GDN hybrid, 2:1  (16 GDN + 8 full attn, --full-attention-interval 3)
#   b2_gdn6to1  GDN hybrid, 6:1  (21 GDN + 3 full attn, --full-attention-interval 7)
#
# Common backbone: 24 layers / hidden 1024 / ffn 2816 / ailab_slm tokenizer (vocab 64512, untied)
# Data: ml_data__ailab_slm production 8-prefix blend (101B weighted tokens), same for every mode.
set -e
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

CODE_DIR=${CODE_DIR:-$HOME/work/dataset/huashan_zhh_wulan_turbo/github/MindSpeed-LLM}
cd $CODE_DIR
export PYTHONPATH=$CODE_DIR:$PYTHONPATH

MODE=${MODE:-a0}
NPUS_PER_NODE=${NPUS_PER_NODE:-4}
MASTER_PORT=${MASTER_PORT:-60317}
RUN_ROOT=${RUN_ROOT:-$HOME/work/dataset/huashan_zhh_wulan_turbo/structure/runs}
RUN_DIR=$RUN_ROOT/s1_${MODE}_340m
DATA_CACHE=${DATA_CACHE:-$RUN_ROOT/data_cache}

TRAIN_ITERS=${TRAIN_ITERS:-20400}          # 20400 * 98304 tokens ~= 2.0B (round 1)
SAVE_INTERVAL=${SAVE_INTERVAL:-5000}
EVAL_INTERVAL=${EVAL_INTERVAL:-1000}
EVAL_ITERS=${EVAL_ITERS:-20}
MBS=${MBS:-6}
GBS=${GBS:-24}                             # = MBS * 4 NPUs, one grad-accum-free step
SEQ_LENGTH=${SEQ_LENGTH:-4096}
LR=${LR:-3e-4}
MIN_LR=${MIN_LR:-3e-5}
MASTER_ADDR=${MASTER_ADDR:-localhost}

TOKENIZER=${TOKENIZER:-$HOME/work/dataset/huashan_zhh_wulan_pfs/hf_model/ailab_slm_0_5b}
ML_DATA=${ML_DATA:-$HOME/work/dataset/warmup_huashan_zhh_wulan_pfs/ml_data/ml_data__ailab_slm}

export HCCL_CONNECT_TIMEOUT=1800
export CPU_AFFINITY_CONF=1
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export NPU_ASD_ENABLE=0
export MIND_SPEED_LOG_LEVEL=ERROR

mkdir -p $RUN_DIR $DATA_CACHE

DISTRIBUTED_ARGS="--nproc_per_node $NPUS_PER_NODE --nnodes 1 --node_rank 0 --master_addr $MASTER_ADDR --master_port $MASTER_PORT"

# ---- shared backbone & training config ----
COMMON_GPT_ARGS="
    --use-mcore-models \
    --tokenizer-type PretrainedFromHF \
    --tokenizer-name-or-path ${TOKENIZER} \
    --tokenizer-not-use-fast \
    --make-vocab-size-divisible-by 1 \
    --padded-vocab-size 64512 \
    --num-layers 24 \
    --hidden-size 1024 \
    --ffn-hidden-size 2816 \
    --num-attention-heads 16 \
    --max-position-embeddings ${SEQ_LENGTH} \
    --disable-bias-linear \
    --position-embedding-type rope \
    --use-rotary-position-embeddings \
    --normalization RMSNorm \
    --swiglu \
    --rmsnorm-weight-in-fp32 \
    --add-rmsnorm-offset \
    --attention-softmax-in-fp32 \
    --no-gradient-accumulation-fusion \
    --qk-layernorm \
    --untie-embeddings-and-output-weights \
    --norm-epsilon 1e-06 \
    --init-method-std 0.01 \
"

# ---- per-structure args ----
case $MODE in
  a0)
    GPT_ARGS="
        --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
        --group-query-attention \
        --num-query-groups 4 \
        --rotary-base 100000 \
    " ;;
  a1_swa)
    GPT_ARGS="
        --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
        --group-query-attention \
        --num-query-groups 4 \
        --rotary-base 100000 \
        --sliding-window 1024 \
    " ;;
  b1_gdn2to1)
    GPT_ARGS="
        --spec mindspeed_llm.tasks.models.spec.qwen3_next_spec layer_spec \
        --group-query-attention \
        --num-query-groups 2 \
        --full-attention-interval 3 \
        --mamba-d-conv 4 \
        --mamba-expand 1 \
        --linear-key-head-dim 256 \
        --linear-num-key-heads 4 \
        --linear-num-value-heads 4 \
        --linear-value-head-dim 256 \
        --partial-rotary-factor 0.25 \
        --rotary-base 10000 \
        --mamba-chunk-size 64 \
        --use-triton-gdn \
        --loss-compute-mode default \
        --loss-chunk-size 1024 \
        --no-enable-linear-qkv \
    " ;;
  b2_gdn6to1)
    GPT_ARGS="
        --spec mindspeed_llm.tasks.models.spec.qwen3_next_spec layer_spec \
        --group-query-attention \
        --num-query-groups 2 \
        --full-attention-interval 7 \
        --mamba-d-conv 4 \
        --mamba-expand 1 \
        --linear-key-head-dim 256 \
        --linear-num-key-heads 4 \
        --linear-num-value-heads 4 \
        --linear-value-head-dim 256 \
        --partial-rotary-factor 0.25 \
        --rotary-base 10000 \
        --mamba-chunk-size 64 \
        --use-triton-gdn \
        --loss-compute-mode default \
        --loss-chunk-size 1024 \
        --no-enable-linear-qkv \
    " ;;
  *) echo "unknown MODE=$MODE"; exit 1 ;;
esac

# ---- production 101B-token blend, identical across modes (weights: dclm 1, siye_zh 1, stack_edu 1, megamath 0.4+0.4, exams 0.05+0.1+0.05) ----
DATA_ARGS="
    --data-path 1 $ML_DATA/dclm_top10/dclm_top_0_text \
                 1 $ML_DATA/siye_zh_edu_4p_combin/all_r13_b9_4plus_v0_text \
                 1 $ML_DATA/stack_edu/stack_edu_all_text \
                 0.4 $ML_DATA/megamath/megamath_web_0_text \
                 0.4 $ML_DATA/megamath/megamath_web_1_text \
                 0.05 $ML_DATA/data_contamination_strict/exams_zh_clean_text \
                 0.1 $ML_DATA/data_contamination_strict/siye_exams_zh_new_clean_text \
                 0.05 $ML_DATA/data_contamination_strict/siye_exams_en_wony_clean_text \
    --split 98,2,0 \
    --data-cache-path $DATA_CACHE \
"

OPTIMIZE_ARGS="
    --use-flash-attn \
    --use-fused-rotary-pos-emb \
    --use-fused-swiglu \
    --no-masked-softmax-fusion \
    --use-distributed-optimizer \
"

# Hybrid (GDN+attn) layer stacks have holes in the per-layer dist-ckpt sharding axis
# (dt_bias/A_log/in_proj_ba exist on 16 of 24 layers; qkv on 8), which fails
# validate_sharding_integrity at save time. Legacy torch format has per-layer keys and
# saves fine; it is also directly readable by convert_ckpt_v2 (see eval_lmeval.sh).
case $MODE in
  b1_gdn2to1|b2_gdn6to1) CKPT_FORMAT_ARGS="--ckpt-format torch" ;;
  *)                     CKPT_FORMAT_ARGS="" ;;
esac

TRAIN_ARGS="
    --micro-batch-size ${MBS} \
    --global-batch-size ${GBS} \
    --lr ${LR} \
    --lr-decay-style cosine \
    --min-lr ${MIN_LR} \
    --weight-decay 1e-1 \
    --lr-warmup-iters ${LR_WARMUP:-1024} \
    --attention-dropout 0.0 \
    --hidden-dropout 0.0 \
    --clip-grad 1.0 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --initial-loss-scale 4096 \
    --seed 42 \
    --bf16 \
    --train-iters ${TRAIN_ITERS} \
    --seq-length ${SEQ_LENGTH} \
"

MODEL_PARALLEL_ARGS="
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 1 \
"

OUTPUT_ARGS="
    --log-interval 10 \
    --save-interval ${SAVE_INTERVAL} \
    --eval-interval ${EVAL_INTERVAL} \
    --eval-iters ${EVAL_ITERS} \
    --log-timers-to-tensorboard \
    --tensorboard-dir $RUN_DIR/tb \
    --ckpt-assume-constant-structure \
    --no-load-optim \
    --no-load-rng \
"

echo "=== structure exp: MODE=$MODE iters=$TRAIN_ITERS run_dir=$RUN_DIR ==="
torchrun $DISTRIBUTED_ARGS pretrain_gpt.py \
    $COMMON_GPT_ARGS \
    $GPT_ARGS \
    $DATA_ARGS \
    $TRAIN_ARGS \
    $MODEL_PARALLEL_ARGS \
    $OPTIMIZE_ARGS \
    $OUTPUT_ARGS \
    $CKPT_FORMAT_ARGS \
    --save $RUN_DIR/ckpt \
    --distributed-backend nccl \
    --transformer-impl local \
    2>&1 | tee $RUN_DIR/train.log
