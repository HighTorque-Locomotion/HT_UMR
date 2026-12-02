#!/usr/bin/env bash
# Native cold builder: no source cache, prepared dataset, interpreter or Python modules.
set -euo pipefail
binary=$(realpath "$1")
root=$(realpath "$2")
config=$(realpath "$3")
motion=$(realpath "$4")
model=$(realpath "$5")
assets=$(realpath "$6")
output=$(realpath -m "$7")
mkdir -p "$output"
args=(--die-with-parent --unshare-all --dir /bin --dir /runtime --dir /runtime/lib --dir /lib64 --proc /proc --dev /dev --tmpfs /tmp)
args+=(--ro-bind "$binary" /bin/umr-native --ro-bind /usr/bin/strace /bin/strace)
mapfile -t libs < <(ldd "$binary" /usr/bin/strace | awk '/=> \/.* \(/ {print $3} /^[[:space:]]*\/.* \(/ {print $1}' | sort -u)
for lib in "${libs[@]}"; do
  base=$(basename "$lib")
  case "$base" in libpython*) echo "Python ELF dependency: $lib" >&2; exit 1;; esac
  readelf -h "$lib" >/dev/null
  args+=(--ro-bind "$lib" "/runtime/lib/$base")
  case "$base" in ld-linux*) args+=(--ro-bind "$lib" "/lib64/$base");; esac
done
args+=(--ro-bind "$root/robot_configs" "$root/robot_configs" --ro-bind "$config" "$config" --ro-bind "$motion" "$motion" --ro-bind "$model" "$model" --ro-bind "$assets" "$assets")
args+=(--bind "$output" "$output" --chdir "$output" --clearenv --setenv PATH /bin --setenv LD_LIBRARY_PATH /runtime/lib --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv HOME "$output")
bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o "$output/dataset.trace" /bin/umr-native build-correspondence --root "$root" --config "$config" --out "$output/dataset.npz" > "$output/dataset.log" 2>&1
if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+' "$output/dataset.trace"; then
  echo 'Unexpected Python access' >&2; exit 1
fi
printf '%s\n' 'Native cold dataset builder completed without Python'
