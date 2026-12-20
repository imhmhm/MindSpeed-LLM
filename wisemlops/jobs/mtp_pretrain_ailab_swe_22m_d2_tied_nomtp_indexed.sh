#!/bin/bash
# One AILab SWE epoch via Megatron IndexedDataset (text and category fields).
# Share the d2 schedule, per-host cache policy and probe with the packed job.
set -eo pipefail
export SWE_DATA_FORMAT=indexed
exec bash "$(dirname "$0")/mtp_pretrain_ailab_swe_22m_d2_tied_nomtp.sh"
