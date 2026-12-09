#!/usr/bin/env bash
# Prepare the TileLang variant of the verl linear_cross_entropy task: same pinned source as
# ../verl_lce, but the declared source and the task runner target the TileLang backend (topk=1).
set -euo pipefail
if [[ $# != 2 ]]; then
  printf 'Usage: bash %s <verl-checkout> <new-task-directory>\n' "$0" >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
task_dir=$(bash "$here/../verl_lce/prepare.sh" "$1" "$2")
cp -- "$here/config.yaml" "$task_dir/config.yaml"
cp -- "$here/task_runner.py" "$task_dir/scripts/task_runner.py"
printf '%s\n' "$task_dir"
