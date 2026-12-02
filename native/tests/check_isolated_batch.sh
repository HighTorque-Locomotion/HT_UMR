#!/usr/bin/env bash
# Native batch, GPU feeder and CPU worker in an ELF/assets-only filesystem.
set -euo pipefail
binary=$(realpath "$1")
source_root=$(realpath "$2")
config=$(realpath "$3")
batch_config=$(realpath "$4")
inputs=$(realpath "$5")
slots=$(realpath "$6")
model_dir=$(realpath "$7")
robot_assets=$(realpath "$8")
output=$(realpath -m "$9")
mkdir -p "$output"
cp -a "$robot_assets" "$output/robot_assets"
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
for device in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do args+=(--dev-bind "$device" "$device"); done
mapfile -t drivers < <(ldconfig -p | awk '/libcuda.so.1 |libnvidia-ptxjitcompiler.so.1 |libnvidia-nvvm.so.4 / {if ($0 ~ /x86-64/) print $NF}')
for lib in "${drivers[@]}"; do args+=(--ro-bind "$lib" "/runtime/lib/$(basename "$lib")"); done
args+=(--ro-bind "$source_root/robot_configs" "$source_root/robot_configs")
args+=(--ro-bind "$source_root/assets/smplx_parts_segm.pkl" "$source_root/assets/smplx_parts_segm.pkl")
for file in "$config" "$batch_config" "$slots" "$model_dir/SMPLX_NEUTRAL.npz" "$inputs"; do args+=(--ro-bind "$file" "$file"); done
args+=(--bind "$output/robot_assets" "$robot_assets" --bind "$output" /output --chdir "$source_root" --clearenv --setenv PATH /bin --setenv LD_LIBRARY_PATH /runtime/lib --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv HOME /output --setenv UMR_BATCH_PROFILE 1)
bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o /output/batch.trace /bin/umr-native batch --root "$source_root" --config "$config" --batch-config "$batch_config" --motion-folder "$inputs" --output-root /output/results --temp-config-root /output/configs --retarget-gpus 0 > "$output/batch.log" 2>&1
if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+' "$output/batch.trace"; then
  echo 'Unexpected Python access' >&2; exit 1
fi
printf '%s\n' 'Native batch/feeder/CPU workers passed without Python in ELF-only filesystem'
