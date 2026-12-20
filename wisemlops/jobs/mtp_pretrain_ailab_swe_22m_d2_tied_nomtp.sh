#!/bin/bash
# WiseMLOps: one AILab SWE R2 epoch, d2, tied lookup/head, no MTP, AdamW 1.2e-3.
# The default runs the 120-step probe and continues the same full-length schedule.
set -eo pipefail
export SWE_ARM=d2 SWE_CLOUD_RECIPE=d2_tied_nomtp
# Stage the complete training stream once per host. Keep metadata-only preflight cheap.
if [[ ${SWE_MODE:-full} != preflight ]]; then
    export SWE_STAGE_CACHE=${SWE_STAGE_CACHE:-1}
fi
exec bash "$(dirname "$0")/mtp_pretrain_ailab_swe_22m.sh"
