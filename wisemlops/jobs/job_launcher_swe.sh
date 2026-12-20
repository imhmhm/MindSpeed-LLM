#!/bin/bash
# WiseMLOps SWE entry point. JOB_INDEX=1: IndexedDataset, JOB_INDEX=2: Packed.
set -eo pipefail

jobs_dir=$(dirname "$0")
if [[ ! ${JOB_INDEX:-} =~ ^[1-9][0-9]*$ || ! -f "$jobs_dir/debug-mtp_swe-${JOB_INDEX:-}.sh" ]]; then
    echo "Set JOB_INDEX to 1 (IndexedDataset) or 2 (Packed)." >&2
    exit 2
fi
echo "SWE JOB_INDEX=$JOB_INDEX script=debug-mtp_swe-${JOB_INDEX}.sh"
exec bash "$jobs_dir/debug-mtp_swe-${JOB_INDEX}.sh"
