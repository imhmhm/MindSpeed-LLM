#!/bin/bash
# Long-seq bench for one s1 mode: convert final ckpt (iter 20400) to HF if needed,
# then run bench_longseq.py on a single NPU. Launch one instance per mode/NPU.
#
# Usage: bash bench_all.sh <a0|a1_swa|b1_gdn2to1|b2_gdn6to1> <npu_id>
set -e
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

CODE_DIR=${CODE_DIR:-$HOME/work/dataset/huashan_zhh_wulan_turbo/github/MindSpeed-LLM}
RUN_ROOT=${RUN_ROOT:-$HOME/work/dataset/huashan_zhh_wulan_turbo/structure/runs}
cd $CODE_DIR
export PYTHONPATH=$CODE_DIR:$PYTHONPATH
export HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

MODE=$1
NPU=$2
ITER=iter_0020400
RUN=$RUN_ROOT/s1_${MODE}_340m
CKPT=$RUN/ckpt
HF=$RUN/hf

case $MODE in
  a0)         HF_TYPE=qwen3;      CFG=qwen3_340m ;;
  a1_swa)     HF_TYPE=qwen3;      CFG=qwen3_340m_swa ;;
  b1_gdn2to1) HF_TYPE=qwen3-next; CFG=qwen3_next_gdn2to1 ;;
  b2_gdn6to1) HF_TYPE=qwen3-next; CFG=qwen3_next_gdn6to1 ;;
  *) echo "unknown MODE=$MODE"; exit 1 ;;
esac

if [ ! -f $HF/$ITER/config.json ]; then
  if [ -f $CKPT/$ITER/mp_rank_00/model_optim_rng.pt ]; then
    LOAD_DIR=$CKPT
  else
    python experiments/structure/distcp_to_pt.py --ckpt-dir $CKPT --iters 20400 --out $RUN/ckpt_legacy
    LOAD_DIR=$RUN/ckpt_legacy
  fi
  python convert_ckpt_v2.py \
      --load-model-type mg --save-model-type hf --model-type-hf $HF_TYPE \
      --load-dir $LOAD_DIR --ckpt-iter 20400 --save-dir $HF \
      --hf-cfg-dir experiments/structure/hf_cfg/$CFG --merge-layers-safetensors
fi

python experiments/structure/bench_longseq.py \
    --hf-dir $HF/$ITER --mode $MODE --device npu:$NPU \
    --out $RUN_ROOT/bench_results/${MODE}.json
