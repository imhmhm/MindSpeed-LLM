#!/bin/bash
# AILab d2, tied embeddings, no MTP, AdamW: packed token and category streams.
set -eo pipefail
export SWE_DATA_FORMAT=packed
exec bash "$(dirname "$0")/mtp_pretrain_ailab_swe_22m_d2_tied_nomtp.sh"
