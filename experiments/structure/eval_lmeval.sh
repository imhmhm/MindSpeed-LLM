#!/bin/bash
# lm-eval evaluation for the s1 structure experiments (runs on saved mcore ckpts).
#
# Usage: MODE=<a0|a1_swa|b1_gdn2to1|b2_gdn6to1> [CKPT_ITER=<iter|latest>] [NPU=0] [TASKS=...] bash eval_lmeval.sh
#
# Steps: mcore ckpt --convert_ckpt_v2.py--> HF weights (+ailab tokenizer) --lm_eval--> json results
# Datasets are pre-cached (hellaswag/arc/piqa/lambada/openbookqa); offline env vars set below.
set -e
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

CODE_DIR=${CODE_DIR:-$HOME/work/dataset/huashan_zhh_wulan_turbo/github/MindSpeed-LLM}
cd $CODE_DIR
export PYTHONPATH=$CODE_DIR:$PYTHONPATH

MODE=${MODE:-a0}
NPU=${NPU:-0}
RUN_ROOT=${RUN_ROOT:-$HOME/work/dataset/huashan_zhh_wulan_turbo/structure/runs}
CKPT_DIR=$RUN_ROOT/s1_${MODE}_340m/ckpt
HF_DIR=$RUN_ROOT/s1_${MODE}_340m/hf
OUT_DIR=$RUN_ROOT/s1_${MODE}_340m/lmeval
mkdir -p $OUT_DIR
TOKENIZER=${TOKENIZER:-$HOME/work/dataset/huashan_zhh_wulan_pfs/hf_model/ailab_slm_0_5b}
TASKS=${TASKS:-hellaswag,arc_easy,arc_challenge,piqa,lambada_openai,openbookqa}
BATCH_SIZE=${BATCH_SIZE:-16}

# per-family HF conversion target (a*=qwen3 dense, b*=qwen3-next GDN hybrid)
case $MODE in
  a0)          HF_MODEL_TYPE=qwen3;      HF_CFG=qwen3_340m ;;
  a1_swa)      HF_MODEL_TYPE=qwen3;      HF_CFG=qwen3_340m_swa ;;
  b1_gdn2to1)  HF_MODEL_TYPE=qwen3-next; HF_CFG=qwen3_next_gdn2to1 ;;
  b2_gdn6to1)  HF_MODEL_TYPE=qwen3-next; HF_CFG=qwen3_next_gdn6to1 ;;
  *) echo "unknown MODE=$MODE"; exit 1 ;;
esac

if [ -n "$CKPT_ITER" ] && [ "$CKPT_ITER" != "latest" ]; then
  ITER_NUM=$CKPT_ITER
else
  ITER_NUM=$(cat $CKPT_DIR/latest_checkpointed_iteration.txt 2>/dev/null)
fi
[ -n "$ITER_NUM" ] || { echo "no ckpt found under $CKPT_DIR"; exit 1; }
ITER_NAME=iter_$(printf '%07d' $ITER_NUM)

# offline: datasets/tokenizer all local
export HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

echo "=== eval: MODE=$MODE ckpt=$ITER_NAME -> $HF_DIR/$ITER_NAME (npu:$NPU) ==="

# 1) -> HF. b-family runs save legacy torch format (convert directly); a-family
#    torch_dist needs the distcp_to_pt bridge first.
if [ ! -f $HF_DIR/$ITER_NAME/model.safetensors.index.json ]; then
  if [ -f $CKPT_DIR/$ITER_NAME/mp_rank_00/model_optim_rng.pt ]; then
    LOAD_DIR=$CKPT_DIR
  else
    python experiments/structure/distcp_to_pt.py --ckpt-dir $CKPT_DIR --iters $ITER_NUM --out $RUN_DIR/s1_${MODE}_340m/ckpt_legacy
    LOAD_DIR=$RUN_DIR/s1_${MODE}_340m/ckpt_legacy
  fi
  python convert_ckpt_v2.py \
      --load-model-type mg \
      --save-model-type hf \
      --model-type-hf $HF_MODEL_TYPE \
      --load-dir $LOAD_DIR \
      --ckpt-iter $ITER_NUM \
      --save-dir $HF_DIR/$ITER_NAME \
      --hf-cfg-dir experiments/structure/hf_cfg/$HF_CFG \
      --merge-layers-safetensors
fi
# make sure tokenizer files are present (conversion may not copy all of them)
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt special_tokens_map.json; do
  [ -f $HF_DIR/$ITER_NAME/$f ] || cp $TOKENIZER/$f $HF_DIR/$ITER_NAME/ 2>/dev/null || true
done

# 2) lm-eval on NPU (single device; 340M is small)
ACC=0.0 python -m lm_eval \
    --model hf \
    --model_args pretrained=$HF_DIR/$ITER_NAME,dtype=bfloat16,trust_remote_code=True \
    --tasks $TASKS \
    --device npu:$NPU \
    --batch_size $BATCH_SIZE \
    --output_path $OUT_DIR/$ITER_NAME \
    --log_samples 2>&1 | tee ${OUT_DIR}/${ITER_NAME}.log | tail -30
