#!/usr/bin/env bash
# Train the unmodified host (cross-entropy, native classifier) on the same
# class order and label noise as scripts/run_rlt.sh, and report Final/Avg.
#
#   scripts/run_native.sh <host> <dataset> <noise> <seed> [key=value ...]
#
# Takes the same arguments and environment variables as scripts/run_rlt.sh.
set -euo pipefail
RLT_MODE=native exec "$(dirname "${BASH_SOURCE[0]}")/run_rlt.sh" "$@"
