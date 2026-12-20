#!/bin/bash
# WiseMLOps: one AILab SWE R2 epoch, d2, tied lookup/head, no MTP, AdamW 1.2e-3.
# The default runs the 120-step probe and continues the same full-length schedule.
set -eo pipefail
export SWE_ARM=d2 SWE_CLOUD_RECIPE=d2_tied_nomtp
exec bash "$(dirname "$0")/mtp_pretrain_ailab_swe_22m.sh"
