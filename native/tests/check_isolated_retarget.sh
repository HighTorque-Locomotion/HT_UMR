#!/usr/bin/env bash
# Full cached-source retarget CLI in a filesystem containing only whitelisted
# native ELF libraries, model/config/data assets and an output directory.
# No interpreter, Python module, Python extension, or repository scripts mount.
set -euo pipefail
binary=$(realpath "$1")
source_root=$(realpath "$2")
config=$(realpath "$3")
motion=$(realpath "$4")
slots=$(realpath "$5")
model_dir=$(realpath "$6")
cache=$(realpath "$7")
robot_assets=$(realpath "$8")
output=$(realpath -m "$9")
with_source=${10:-false}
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
if [[ "$with_source" == true ]]; then
  for device in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do args+=(--dev-bind "$device" "$device"); done
  mapfile -t drivers < <(ldconfig -p | awk '/libcuda.so.1 |libnvidia-ptxjitcompiler.so.1 |libnvidia-nvvm.so.4 / {if ($0 ~ /x86-64/) print $NF}')
  for lib in "${drivers[@]}"; do args+=(--ro-bind "$lib" "/runtime/lib/$(basename "$lib")"); done
fi
args+=(--ro-bind "$source_root/robot_configs" "$source_root/robot_configs")
args+=(--ro-bind "$source_root/assets/smplx_parts_segm.pkl" "$source_root/assets/smplx_parts_segm.pkl")
for file in "$config" "$motion" "$slots" "$model_dir/SMPLX_NEUTRAL.npz"; do args+=(--ro-bind "$file" "$file"); done
args+=(--ro-bind "$cache" "$cache" --bind "$output/robot_assets" "$robot_assets" --bind "$output" /output --chdir /output --clearenv --setenv PATH /bin --setenv LD_LIBRARY_PATH /runtime/lib --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv HOME /output)
if [[ "$with_source" == true ]]; then
  bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o /output/source.trace /bin/umr-native prepare-source-cache --root "$source_root" --config "$config" --data "$motion" --seq-key clip_a --seq-index 0 --start 0 --end -1 --stride 1 --max-frames 0 --smplx-model-dir "$model_dir" --slots "$slots" --out /output/result.npz --stream-chunk-frames 300 --source-feature-cache /output/features.npycache > "$output/source.log" 2>&1
  cache=/output/features.npycache
fi
bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o /output/retarget.trace /bin/umr-native retarget --root "$source_root" --config "$config" --data "$motion" --seq-key clip_a --seq-index 0 --start 0 --end -1 --stride 1 --max-frames 0 --smplx-model-dir "$model_dir" --slots "$slots" --out /output/result.npz --stream-chunk-frames 300 --source-feature-cache "$cache" > "$output/retarget.log" 2>&1
if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+' "$output/"*.trace; then
  echo 'Unexpected Python access' >&2; exit 1
fi
printf '%s\n' 'Full native cached-source retarget passed without Python in ELF-only filesystem'
