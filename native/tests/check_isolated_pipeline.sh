#!/usr/bin/env bash
# Cold build/train/retarget pipeline with no prepared dataset or slots.
set -euo pipefail
binary=$(realpath "$1")
source_root=$(realpath "$2")
config=$(realpath "$3")
motion=$(realpath "$4")
model_dir=$(realpath "$5")
robot_assets=$(realpath "$6")
original_output=$(realpath -m "$7")
output=$(realpath -m "$8")
mkdir -p "$output/payload"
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
# cuDNN dispatch components are native ELF libraries loaded dynamically.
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
args+=(--ro-bind "$source_root/robot_configs" "$source_root/robot_configs")
args+=(--ro-bind "$source_root/assets/smplx_parts_segm.pkl" "$source_root/assets/smplx_parts_segm.pkl")
for file in "$config" "$motion"; do args+=(--ro-bind "$file" "$file"); done
if [[ -n "${9:-}" ]]; then
  soma_assets=$(realpath "$9")
  args+=(--ro-bind "$soma_assets/SOMA_neutral.npz" "$soma_assets/SOMA_neutral.npz")
else
  args+=(--ro-bind "$model_dir/SMPLX_NEUTRAL.npz" "$model_dir/SMPLX_NEUTRAL.npz")
fi
args+=(--bind "$output/robot_assets" "$robot_assets" --bind "$output" /audit --bind "$output/payload" "$original_output" --chdir "$source_root" --clearenv --setenv PATH /bin --setenv LD_LIBRARY_PATH /runtime/lib --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv HOME /audit --setenv UMR_BATCH_PROFILE 1)
if [[ -n "${9:-}" ]]; then args+=(--setenv UMR_SOMA_ASSETS_PATH "$soma_assets"); fi
if [[ -n "${10:-}" ]]; then
  wrap_assets=$(realpath "${10}")
  args+=(--ro-bind "$wrap_assets/SMPLX/base_body.obj" "$wrap_assets/SMPLX/base_body.obj" --ro-bind "$wrap_assets/SMPLX/SOMA_wrap.obj" "$wrap_assets/SMPLX/SOMA_wrap.obj" --setenv UMR_SOMA_SMPLX_ASSETS_PATH "$wrap_assets")
fi
bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o /audit/pipeline.trace /bin/umr-native pipeline --root "$source_root" --config "$config" --stage all --skip-view > "$output/pipeline.log" 2>&1
if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+' "$output/pipeline.trace"; then
  echo 'Unexpected Python access' >&2; exit 1
fi
printf '%s\n' 'Cold native build/train/retarget pipeline passed without Python in ELF-only filesystem'
