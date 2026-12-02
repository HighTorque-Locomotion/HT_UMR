#!/usr/bin/env bash
# A native-only filesystem: whitelist the executable's ELF dependencies.
# This verifies the implemented config/storage commands, NOT retargeting.
set -euo pipefail
binary=$(realpath "$1")
source_cache=$(realpath "$2")
output=$(realpath -m "$3")
mkdir -p "$output"
printf '%s\n' '{"robot":{"name":"g1"},"huge":1361129467683753853853498429727072845824}' > "$output/config.json"
args=(--die-with-parent --unshare-all --dir /bin --dir /lib --dir /lib64 --dir /usr --dir /usr/lib --dir /lib/x86_64-linux-gnu --dir /usr/lib/x86_64-linux-gnu --proc /proc --dev /dev --tmpfs /tmp)
args+=(--ro-bind "$binary" /bin/umr-native --ro-bind /usr/bin/strace /bin/strace)
mapfile -t libs < <(ldd "$binary" /usr/bin/strace | awk '/=> \/.* \(/ {print $3} /^[[:space:]]*\/.* \(/ {print $1}' | sort -u)
for lib in "${libs[@]}"; do
  case "$lib" in *python*) echo "Python dependency: $lib" >&2; exit 1;; esac
  args+=(--ro-bind "$lib" "$lib")
done
args+=(--ro-bind "$source_cache" /input --bind "$output" /output --chdir /output --clearenv --setenv PATH /bin)
bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o /output/config.trace /bin/umr-native inspect-config --root /output /output/config.json > "$output/config.result.json"
bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o /output/storage.trace /bin/umr-native copy-cache /input /output/native.npz > "$output/storage.result.json"
if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+' "$output/config.trace" "$output/storage.trace"; then
  echo 'Unexpected Python access' >&2; exit 1
fi
printf '%s\n' "Native config and cache commands passed in an ELF-dependency-only filesystem"
