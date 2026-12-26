#!/bin/bash
# WiseMLOps SWE entry point. 1 = D2-CCFS-CFCSx2 AdamW, 2/3 = D2-CSCFx3 Muon + AdamW (tied/untied), 4 = Job 3 with CopyTikTok, 5 = Job 4 with RoPE C.
set -eo pipefail

# Diagnostic only. Do not print arbitrary values, signed URLs or credentials.
echo "SWE ENV node=${VC_TASK_INDEX:-0} (region hints only)"
while IFS= read -r key; do
    [[ $key =~ ^[A-Za-z_][A-Za-z_0-9]*$ ]] || continue
    case ${key^^} in *PASSWORD*|*SECRET*|*TOKEN*|*CREDENTIAL*|*KEY*|*SIGNATURE*|*AUTH*) continue ;; esac
    if [[ ${!key} =~ ^[a-z]{2}-[a-z]+(-[a-z]+)?-[0-9]+[a-z]?$ ]]; then
        printf 'SWE ENV %s=%s\n' "$key" "${!key}"
    elif [[ ${key^^} =~ REGION|(^|_)(ZONE|AZ)($|_) ]]; then
        printf 'SWE ENV %s=<set>\n' "$key"
    fi
done < <(compgen -e | LC_ALL=C sort)

jobs_dir=$(dirname "$0")
if [[ ! ${JOB_INDEX:-} =~ ^[1-9][0-9]*$ || ! -f "$jobs_dir/debug-mtp_swe-${JOB_INDEX:-}.sh" ]]; then
    echo "Set JOB_INDEX to 1 (D2-CCFS-CFCSx2, AdamW), 2/3 (CSCF, tied/untied), 4 (CSCF, untied, CopyTikTok) or 5 (Job 4 with RoPE C)." >&2
    exit 2
fi
echo "SWE JOB_INDEX=$JOB_INDEX script=debug-mtp_swe-${JOB_INDEX}.sh"
exec bash "$jobs_dir/debug-mtp_swe-${JOB_INDEX}.sh"
