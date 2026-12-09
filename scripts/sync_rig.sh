#!/usr/bin/env bash
# Copy the MFlashKV and llama.cpp source trees to another machine, where they are built and run.
#
#   scripts/sync_rig.sh HOST [DIR]
#
# Edits are made here and copied there: only files whose content differs are sent, and their times are left
# alone, so the other machine rebuilds what changed. Build directories, .git and models are not copied, and
# nothing is deleted on the other side. DIR is the folder that holds both checkouts there, by default
# repo/github under the home directory. LLAMA_CPP names the local llama.cpp checkout, by default ../llama.cpp.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ $# -ge 1 ] || { echo "usage: $0 HOST [DIR]" >&2; exit 2; }
host=$1
dir=${2:-repo/github}
for src in "$root" "${LLAMA_CPP:-$root/../llama.cpp}"; do
    rsync -rlci --exclude='.git/' --exclude='build*/' --exclude='build*.log' --exclude='*.o' --exclude='*.ko' --exclude='*.mod*' \
        --exclude='.*.cmd' --exclude='modules.order' --exclude='Module.symvers' --exclude='target_ctl' \
        --exclude='*.deb' --exclude='*.gguf' --exclude='.claude/' "$src/" "$host:$dir/$(basename "$src")/"
done
