#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
  printf 'Usage: bash %s <verl-checkout> <new-task-directory>\n' "$0" >&2
  exit 2
fi

revision=8fe1cc2a81fb97858342081de4aec0ecb7b3f3cd
template_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
checkout=$(realpath -- "$1")
task_dir=$(realpath -m -- "$2")
git -C "$checkout" cat-file -e "$revision^{commit}"

# Require a fresh directory so a previous candidate cannot contaminate the baseline.
mkdir -- "$task_dir"
git -C "$checkout" archive "$revision" verl tests/utils/kernel/linear_cross_entropy |
  tar -x -C "$task_dir"
patch --silent --batch -d "$task_dir" -p1 < "$template_dir/rocm-libdevice.patch"
mkdir -- "$task_dir/scripts"
cp -- "$template_dir/config.yaml" "$task_dir/config.yaml"
cp -- "$template_dir/task_runner.py" "$task_dir/scripts/task_runner.py"
printf '%s\n' "$revision" > "$task_dir/VERL_REVISION"
printf '%s\n' "$task_dir"
