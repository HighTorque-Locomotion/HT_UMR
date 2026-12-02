#!/usr/bin/env bash
# Public folder capture adapter; the Python oracle remains outside isolation.
set -euo pipefail
[[ $1 == view ]] || exit 2
command=("$@")
for ((i=0; i<${#command[@]}; ++i)); do
 case "${command[i]}" in
 --root) command[i+1]=/project;;
 --result-dir) folder=$(realpath "${command[i+1]}");;
 esac
done
audit=$(dirname "${UMR_VISER_TEST_PORT:?}")
printf 'rw\t%s\n' "$folder" > "$audit/mounts.tsv"
exec "$(dirname "$0")/run_isolated_bundle.sh" "${UMR_NATIVE_BUNDLE:?}" "$audit" "$audit/mounts.tsv" -- "${command[@]}"
