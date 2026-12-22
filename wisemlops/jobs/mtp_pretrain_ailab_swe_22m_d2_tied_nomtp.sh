#!/bin/bash
set -e
case ${SWE_DATA_FORMAT:-packed} in
    indexed) exec bash "$(dirname "$0")/debug-mtp_swe-1.sh" ;;
    packed) exec bash "$(dirname "$0")/debug-mtp_swe-2.sh" --legacy-adam ;;
    *) exit 2 ;;
esac
