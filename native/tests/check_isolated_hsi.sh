#!/usr/bin/env bash
# Full HSI entrypoint, including cold object asset generation, without Python.
set -euo pipefail
binary=$(realpath "$1")
root=$(realpath "$2")
fixture=$(realpath "$3")
model_dir=$(realpath "$4")
robot_assets=$(realpath "$5")
slots=$(realpath "$6")
binding=$(realpath "$7")
coacd=$(realpath "$8")
output=$(realpath -m "$9")
mode=${10:-hsi-pipeline}
mkdir -p "$output/fixture" "$output/robot_assets"
cp -a "$fixture/." "$output/fixture/"
cp -a "$robot_assets/." "$output/robot_assets/"
rm -rf "$output/fixture/object_meshes/object_collision" "$output/fixture/work" "$output/fixture/object_mjcf" "$output/fixture/out"
rm -f "$output/fixture/object_meshes/chair.xml" "$output/fixture/result.npz"
args=(--die-with-parent --unshare-all --dir /bin --dir /runtime/lib --dir /lib64 --proc /proc --dev /dev --tmpfs /tmp)
args+=(--ro-bind "$binary" /bin/umr-native --ro-bind /usr/bin/strace /bin/strace --ro-bind "$coacd" /runtime/lib/lib_coacd.so)
mapfile -t libs < <(ldd "$binary" "$coacd" /usr/bin/strace | awk '/=> \/.* \(/ {print $3} /^[[:space:]]*\/.* \(/ {print $1}' | sort -u)
for lib in "${libs[@]}"; do
 base=$(basename "$lib")
 case "$base" in libpython*) echo "Python ELF dependency: $lib" >&2; exit 1;; esac
 readelf -h "$lib" >/dev/null
 args+=(--ro-bind "$lib" "/runtime/lib/$base")
 case "$base" in ld-linux*) args+=(--ro-bind "$lib" "/lib64/$base");; esac
done
# OpenUSD resources contain schemas and plugin metadata, not Python modules.
usd=$(ldd "$binary" | awk '/libusd_ms.so/ {print $3; exit}')
if [[ -n "$usd" ]]; then
 mkdir -p "$output/usd_resources"
 cp -a "$(dirname "$usd")/usd/." "$output/usd_resources/"
 # Schema-generation templates are developer tooling, never runtime assets.
 rm -rf "$output/usd_resources/usd/resources/codegenTemplates"
 usd_resources="$output/usd_resources"
 if find "$usd_resources" -type f \( -name '*.py' -o -name '*.pyc' \) | grep .; then
  echo 'Python file in USD runtime resources' >&2; exit 1
 fi
 args+=(--ro-bind "$usd_resources" /runtime/lib/usd)
fi
cudnn=$(ldd "$binary" | awk '/libcudnn.so/ {print $3; exit}')
if [[ -n "$cudnn" ]]; then
 for lib in "$(dirname "$cudnn")"/libcudnn*.so*; do args+=(--ro-bind "$lib" "/runtime/lib/$(basename "$lib")"); done
fi
for device in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do args+=(--dev-bind "$device" "$device"); done
mapfile -t drivers < <(ldconfig -p | awk '/libcuda.so.1 |libnvidia-ptxjitcompiler.so.1 |libnvidia-nvvm.so.4 / {if ($0 ~ /x86-64/) print $NF}')
for lib in "${drivers[@]}"; do args+=(--ro-bind "$lib" "/runtime/lib/$(basename "$lib")"); done
args+=(--ro-bind "$root/robot_configs" "$root/robot_configs" --ro-bind "$root/assets/smplx_parts_segm.pkl" "$root/assets/smplx_parts_segm.pkl" --ro-bind "$model_dir/SMPLX_NEUTRAL.npz" "$model_dir/SMPLX_NEUTRAL.npz" --ro-bind "$slots" "$slots" --ro-bind "$binding" "$binding")
args+=(--bind "$output/fixture" "$fixture" --bind "$output/robot_assets" "$robot_assets" --bind "$output" /audit --chdir "$root" --clearenv --setenv PXR_PLUGINPATH_NAME /runtime/lib/usd --setenv PATH /bin --setenv LD_LIBRARY_PATH /runtime/lib --setenv HOME /audit --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv UMR_COACD_LIBRARY /runtime/lib/lib_coacd.so)
if [[ "$mode" == adapt-pipeline ]]; then
 rm -rf "$output/fixture/output"
 args+=(--ro-bind "$root/static/adapt_correspondence_viewer" "$root/static/adapt_correspondence_viewer")
 command=(adapt-pipeline --root "$root" --config "$fixture/config.json" --stage all --skip-view)
elif [[ "$mode" == nr-wrapper ]]; then
 raw_nr=$(realpath "${11}")
 mkdir -p "$output/nr_data" "$output/nr_output"
 args+=(--ro-bind "$raw_nr" "$raw_nr" --ro-bind "$root/humanoid_retarget_defaults_nr.json" "$root/humanoid_retarget_defaults_nr.json")
 args+=(--bind "$output/nr_data" "$root/data" --bind "$output/nr_output" "$root/output")
 command=(nr-pipeline --root "$root" --config "$fixture/config.json" --defaults "$root/humanoid_retarget_defaults_nr.json" --out "$fixture/result.npz" --stage all --skip-view)
elif [[ "$mode" == nr-pipeline ]]; then
 raw_nr=$(realpath "${11}")
 rm -rf "$output/fixture/output"
 args+=(--ro-bind "$raw_nr" "$raw_nr")
 command=(pipeline --root "$root" --config "$fixture/config.json" --stage all --skip-view)
elif [[ "$mode" == hiphi-batch ]]; then
 shared_config=$(realpath "${11}")
 shared_motion=$(realpath "${12}")
 args+=(--ro-bind "$shared_config" "$shared_config" --ro-bind "$shared_motion" "$shared_motion")
 command=(hiphi-batch --root "$root" --config "$fixture/config.json" --defaults "$fixture/defaults.json" --batch-config "$fixture/batch.json" --force-retarget)
else
 command=(hsi-pipeline --root "$root" --config "$fixture/config.json" --defaults "$fixture/defaults.json" --stage retarget --skip-view --work-dir "$fixture/work" --force-retarget)
fi
bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o /audit/runtime.trace /bin/umr-native "${command[@]}" > "$output/runtime.log" 2>&1
if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+' "$output/runtime.trace"; then echo 'Unexpected Python access' >&2; exit 1; fi
printf '%s\n' "Native $mode entrypoint completed in ELF-only filesystem"
