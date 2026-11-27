#!/bin/bash
# s1-v2: 0.2-0.3B dense structure comparison on Ascend 910B (4x NPU, DP=4)
#
# Usage:  MODE=<a0|b1_gdn2to1|b2_gdn3to1|c1_swa5to1|c2_swa3to1|d1_tri|d1t|d2_conv_swa|a1_swa> [TRAIN_ITERS=...] bash pretrain_s1v2.sh
#   a0          dense GQA 16Q/4KV@128 full attention (baseline, v2-attention isomorphic)
#   b1_gdn2to1  GDN hybrid 2:1  (8 GDN W1024 + 4 gated attn, interval 3, FFN 4288)
#   b2_gdn3to1  GDN hybrid 3:1  (9 GDN W1024 + 3 gated attn, interval 4, FFN 4288)
#   c1_swa5to1  [swa x5, full] x2, W1024; 0.2800B == a0 exactly
#   c2_swa3to1  [swa x3, full] x3 (full at {4,8,12}), W1024; 0.2800B == a0 exactly
#   d1_tri      [conv x2, swa, full] x3 (blocky tri-hybrid), conv k7, swa W256, conv-ffn 4480; 0.2808B
#   d1t         LFM3-faithful 12L: exact first half of LFM3-1.7B layer_types
#               ccfcscfcscfc (7c+3f+2s, attention never adjacent); conv-ffn 4480; 0.2810B
#   d1_14l      LFM3 full-cycle replica 14L: cc + [(fc)(sc)]x3 = ccfcscfcscfcsc
#               (8c+3f+3s, ratio 57/21/21 ~ LFM3 54/25/21); UNIFORM ffn 3456 (27x128); 0.2798B
#   d2_conv_swa [conv, swa] x6 (no global attention), conv k7, W256, conv-ffn 4480; 0.2808B
#   a1_swa      12x SWA-1024 (pure-local extreme; RUN LAST, reference only)
#
# Experiment-variant knobs (lr/optimizer sweeps): LR / MIN_LR / LR_WARMUP / TRAIN_ITERS
# are env vars; RUN_SUFFIX appends to the run dir (e.g. RUN_SUFFIX=_lr6e4_4k) so sweeps
# never overwrite the anchor run; OPT_EXTRA injects extra optimizer args
# (e.g. OPT_EXTRA="--optimizer muon" — MindSpeed backport, bf16 + distributed-optimizer OK).
#
# Anchor: 12L / hidden 1024 / ffn 4096 / tied embedding / vocab 64512
#   a0 = a1 = 0.2800B; b1 = 0.2799B (-0.04%), b2 = 0.2818B (+0.63%) with FFN=4288
#   (W1280 compensation +0.07% blocked: MindSpeed GDN requires lnv % lnk == 0 —
#    fix_query_key_value_ordering hardcodes per-key-group ba/qkvz reshape. FFN
#    compensation chosen instead: zero code risk, both b-groups share ffn 4288.)
#   Verified by experiments/structure/param_check.py + smoke ckpt key sums;
#   megatron log underreports GDN hybrid groups — always confirm on ckpt keys.
#
# Throughput bookkeeping (this round): TRAINING tokens/s/NPU only
#   = 98304 tokens-per-iter / (ms-per-iter * 4 NPUs); no inference bench this round.
# Speed comparisons are ONLY valid within equal-kernel-maturity groups:
#   a0/b1/b2 all run production fast kernels (FApNPU / triton-ascend GDN).
#   d-family (gated short conv) currently has torch-baseline kernels only — its
#   speed numbers are reference-only until the AscendC/triton-ascend conv lands.
# c1/c2 use --hybrid-layer-pattern (per-layer sliding window; admission tests in
# experiments/structure/tests/test_hybrid_swa.py). d1/d2 additionally use 'c' conv
# layers + --conv-ffn-hidden-size per-layer iso-param (tests:
# experiments/structure/tests/test_hybrid_pattern_conv.py); conv kernels are the
# torch baseline — speed numbers reference-only until the Ascend kernel lands.
set -e
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

CODE_DIR=${CODE_DIR:-$HOME/work/dataset/huashan_zhh_wulan_turbo/github/MindSpeed-LLM}
cd $CODE_DIR
export PYTHONPATH=$CODE_DIR:$PYTHONPATH

MODE=${MODE:-a0}
NPUS_PER_NODE=${NPUS_PER_NODE:-4}
MASTER_PORT=${MASTER_PORT:-60317}
RUN_ROOT=${RUN_ROOT:-$HOME/work/dataset/huashan_zhh_wulan_turbo/structure/runs}
RUN_SUFFIX=${RUN_SUFFIX:-}          # distinguishes lr/optimizer sweep variants
RUN_DIR=$RUN_ROOT/s1v2_${MODE}${RUN_SUFFIX}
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

# ---- per-mode ffn (must be set BEFORE COMMON_GPT_ARGS expansion below) ----
# b-groups: ffn 4288 compensates GDN(W1024) block being lighter than GQA(+gated) —
# script-verified b1 -0.04% / b2 +0.63% vs a0 (param_check.py). a-groups keep 4096.
case $MODE in
  b1_gdn2to1|b2_gdn3to1) FFN=${FFN:-4288} ;;
  d1_14l)                FFN=${FFN:-3456} ;;  # uniform 128-aligned downsize keeps 14L in band
  *)                     FFN=${FFN:-4096} ;;
esac

# ---- shared backbone & training config (12L/1024, TIED) ----
COMMON_GPT_ARGS="
    --use-mcore-models \
    --tokenizer-type PretrainedFromHF \
    --tokenizer-name-or-path ${TOKENIZER} \
    --tokenizer-not-use-fast \
    --make-vocab-size-divisible-by 1 \
    --padded-vocab-size 64512 \
    --num-layers 12 \
    --hidden-size 1024 \
    --ffn-hidden-size ${FFN} \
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
        --kv-channels 128 \
        --rotary-base 100000 \
    " ;;
  a1_swa)  # pure-local extreme — run LAST this round, reference only
    GPT_ARGS="
        --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
        --group-query-attention \
        --num-query-groups 4 \
        --kv-channels 128 \
        --rotary-base 100000 \
        --sliding-window 1024 \
    " ;;
  b1_gdn2to1)  # 8 GDN(W1024) + 4 gated attn; FFN=4288 iso-param compensation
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
  b2_gdn3to1)  # 9 GDN(W1024) + 3 gated attn; FFN=4288 iso-param compensation
    GPT_ARGS="
        --spec mindspeed_llm.tasks.models.spec.qwen3_next_spec layer_spec \
        --group-query-attention \
        --num-query-groups 2 \
        --full-attention-interval 4 \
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
  c1_swa5to1)  # [swa x5, full] x2 (Gemma 5:1 interleave), window 1024; 0.2800B
    GPT_ARGS="
        --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
        --group-query-attention \
        --num-query-groups 4 \
        --kv-channels 128 \
        --rotary-base 100000 \
        --sliding-window 1024 \
        --hybrid-layer-pattern sssssfsssssf \
    " ;;
  c2_swa3to1)  # [swa x3, full] x3 (global 1/4, full at {4,8,12} aligning b2), window 1024; 0.2800B
    GPT_ARGS="
        --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
        --group-query-attention \
        --num-query-groups 4 \
        --kv-channels 128 \
        --rotary-base 100000 \
        --sliding-window 1024 \
        --hybrid-layer-pattern sssfsssfsssf \
    " ;;
  d1_tri)  # [conv x2, swa x1, full x1] x3 (LFM3 13:5:6 scaled), conv k7, swa W256 (LFM3), conv-ffn 4480; 0.2808B
    GPT_ARGS="
        --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
        --group-query-attention \
        --num-query-groups 4 \
        --kv-channels 128 \
        --rotary-base 100000 \
        --sliding-window 256 \
        --hybrid-layer-pattern ccsfccsfccsf \
        --conv-kernel-size 7 \
        --conv-ffn-hidden-size 4480 \
    " ;;
  d1t)  # LFM3-faithful 12L = exact first half of LFM3-1.7B layer_types
        # ccfcscfcscfc (7 conv k7 + 3 full + 2 swa W256, attention never adjacent);
        # conv-ffn 4480 (same as d1); 0.2810B +0.35%
    GPT_ARGS="
        --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
        --group-query-attention \
        --num-query-groups 4 \
        --kv-channels 128 \
        --rotary-base 100000 \
        --sliding-window 256 \
        --hybrid-layer-pattern ccfcscfcscfc \
        --conv-kernel-size 7 \
        --conv-ffn-hidden-size 4480 \
    " ;;
  d1_14l)  # LFM3 FULL-CYCLE replica: cc + [(f c)(s c)]x3 = ccfcscfcscfcsc
           # 14L 8c+3f+3s (57/21/21 ~ LFM3 54/25/21); UNIFORM ffn 3456 (27x128, 128-aligned);
           # 0.2798B -0.07% (param_check lfm3_full_cycle_plan). Overrides --num-layers 14.
    GPT_ARGS="
        --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
        --group-query-attention \
        --num-query-groups 4 \
        --kv-channels 128 \
        --rotary-base 100000 \
        --num-layers 14 \
        --sliding-window 256 \
        --hybrid-layer-pattern ccfcscfcscfcsc \
        --conv-kernel-size 7 \
        --conv-ffn-hidden-size 3456 \
    " ;;
  d2_conv_swa)  # [conv, swa] x6, no global attention (LFM2 idea + local window); conv k7, W256, conv-ffn 4480; 0.2808B
    GPT_ARGS="
        --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
        --group-query-attention \
        --num-query-groups 4 \
        --kv-channels 128 \
        --rotary-base 100000 \
        --sliding-window 256 \
        --hybrid-layer-pattern cscscscscscs \
        --conv-kernel-size 7 \
        --conv-ffn-hidden-size 4480 \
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

# Hybrid (GDN+attn) layer stacks have holes in the per-layer dist-ckpt sharding axis,
# which fails validate_sharding_integrity at save time (see README known-issue 1).
# Legacy torch format saves fine and is directly readable by convert_ckpt_v2.
case $MODE in
  b1_gdn2to1|b2_gdn3to1|d1_tri|d1t|d1_14l|d2_conv_swa) CKPT_FORMAT_ARGS="--ckpt-format torch" ;;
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
    --log-interval ${LOG_INTERVAL:-10} \
    --save-interval ${SAVE_INTERVAL} \
    --eval-interval ${EVAL_INTERVAL} \
    --eval-iters ${EVAL_ITERS} \
    --log-timers-to-tensorboard \
    --tensorboard-dir $RUN_DIR/tb \
    --ckpt-assume-constant-structure \
    --no-load-optim \
    --no-load-rng \
"

echo "=== structure exp s1-v2: MODE=$MODE iters=$TRAIN_ITERS run_dir=$RUN_DIR ==="
torchrun $DISTRIBUTED_ARGS pretrain_gpt.py \
    $COMMON_GPT_ARGS \
    $GPT_ARGS \
    $DATA_ARGS \
    $TRAIN_ARGS \
    $MODEL_PARALLEL_ARGS \
    $OPTIMIZE_ARGS \
    ${OPT_EXTRA:-} \
    $OUTPUT_ARGS \
    $CKPT_FORMAT_ARGS \
    --save $RUN_DIR/ckpt \
    --distributed-backend nccl \
    --transformer-impl local \
    2>&1 | tee $RUN_DIR/train.log
