#!/bin/bash
# AILab d2, tied embeddings, no MTP, AdamW: Megatron text and category IndexedDatasets.
set -eo pipefail
export SWE_DATA_FORMAT=indexed
exec bash "$(dirname "$0")/mtp_pretrain_ailab_swe_22m_d2_tied_nomtp.sh"
