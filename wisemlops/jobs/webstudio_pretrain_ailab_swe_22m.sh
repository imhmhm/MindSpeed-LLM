#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:$PWD/experiments/swe_pretrain:${PYTHONPATH:-}" USE_OBS=0
export TASK_QUEUE_ENABLE=2 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SWE_ARM=${1:?inkling or d2} MA_NUM_GPUS=${MA_NUM_GPUS:-8}
shift
export SWE_LOSS=${SWE_LOSS:-swarm} SWE_ATTENTION=${SWE_ATTENTION:-split}
case "$SWE_LOSS" in role|swarm) ;; *) exit 2 ;; esac
case "$SWE_ATTENTION" in tiled|split) ;; *) exit 2 ;; esac
case "$SWE_ARM" in inkling) width=576 ;; d2) width=680 ;; *) exit 2 ;; esac
: "${SWE_UPSTREAM:?}" "${SWE_ASSETS:?}" "${SWE_DATA:?}" "${SWE_DEV:?}" "${SWE_SAVE:?}"
data_args=()
if [[ ${SWE_DATA_FORMAT:-packed} == indexed ]]; then
    data_args=(dataset_name=swe_pretrain_21mix_indexed 'data_prefixes_and_weights=[part-000_text_document]')
fi
python wisemlops/launch.py --config wisemlops/configs/ailab_swe_22m.yaml \
    mount_dataset_mtp_task="$SWE_ASSETS" mount_dataset_ml_data="$SWE_DATA" \
    ffn-hidden-size="$width" global-batch-size="$MA_NUM_GPUS" "$@" "${data_args[@]}"
