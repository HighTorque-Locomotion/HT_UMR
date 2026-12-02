#!/usr/bin/env bash
# Run the complete trainer with only native ELF libraries and an NPZ dataset.
set -euo pipefail
binary=$(realpath "$1")
dataset=$(realpath "$2")
output=$(realpath -m "$3")
shift 3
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
# cuDNN dispatches component libraries through dlopen; ldd cannot enumerate them.
cudnn=$(ldd "$binary" | awk '/libcudnn.so/ {print $3; exit}')
if [[ -n "$cudnn" ]]; then
  for lib in "$(dirname "$cudnn")"/libcudnn*.so*; do
    readelf -h "$lib" >/dev/null
    args+=(--ro-bind "$lib" "/runtime/lib/$(basename "$lib")")
  done
fi
for device in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do args+=(--dev-bind "$device" "$device"); done
mapfile -t drivers < <(ldconfig -p | awk '/libcuda.so.1 |libnvidia-ptxjitcompiler.so.1 |libnvidia-nvvm.so.4 / {if ($0 ~ /x86-64/) print $NF}')
for lib in "${drivers[@]}"; do args+=(--ro-bind "$lib" "/runtime/lib/$(basename "$lib")"); done
args+=(--ro-bind "$dataset" "$dataset" --bind "$output" "$output" --chdir "$output" --clearenv --setenv PATH /bin --setenv LD_LIBRARY_PATH /runtime/lib --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv HOME "$output")
bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o "$output/training.trace" /bin/umr-native train-correspondence --data "$dataset" --out-dir "$output" "$@" > "$output/training.log" 2>&1
if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+' "$output/training.trace"; then
  echo 'Unexpected Python access' >&2; exit 1
fi
printf '%s\n' 'Native trainer completed in ELF-only filesystem without Python'
