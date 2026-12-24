#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
archive=logs/validation/m3_motion_v12/m3_v12_motion.tar.gz
ssh -o StrictHostKeyChecking=yes -o ConnectTimeout=6 nvidia@192.168.3.108 'set -eu; d=$(mktemp -d); tar xzf - -C "$d"; bash "$d/install.sh"' <"$archive"
