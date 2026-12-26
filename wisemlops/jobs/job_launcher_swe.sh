#!/bin/bash
# WiseMLOps SWE entry point. 1 = D2-CCFS-CFCSx2 AdamW, 2/3 = D2-CSCFx3 Muon + AdamW (tied/untied), 4 = Job 3 with CopyTikTok, 5 = Job 4 with RoPE C.
set -eo pipefail

jobs_dir=$(dirname "$0")
if [[ ! ${JOB_INDEX:-} =~ ^[1-9][0-9]*$ || ! -f "$jobs_dir/debug-mtp_swe-${JOB_INDEX:-}.sh" ]]; then
    echo "Set JOB_INDEX to 1 (D2-CCFS-CFCSx2, AdamW), 2/3 (CSCF, tied/untied), 4 (CSCF, untied, CopyTikTok) or 5 (Job 4 with RoPE C)." >&2
    exit 2
fi
echo "SWE JOB_INDEX=$JOB_INDEX script=debug-mtp_swe-${JOB_INDEX}.sh"
exec bash "$jobs_dir/debug-mtp_swe-${JOB_INDEX}.sh"
