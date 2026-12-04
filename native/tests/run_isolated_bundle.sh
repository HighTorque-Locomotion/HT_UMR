#!/usr/bin/env bash
# Read-only bundle plus explicit asset/output allowlist. No Python installation.
# Usage: run_isolated_bundle.sh BUNDLE AUDIT MOUNTS_TSV -- native arguments...
# TSV rows: ro|rw<TAB>absolute host path<TAB>optional absolute destination.
set -euo pipefail
bundle=$(realpath "$1"); audit=$(realpath -m "$2"); mounts=$(realpath "$3"); shift 3
[[ ${1:-} == -- ]] || exit 2
shift
mkdir -p "$audit/tools/lib"
cp -L /usr/bin/strace "$audit/tools/strace"
while IFS= read -r lib; do cp -L "$lib" "$audit/tools/lib/$(basename "$lib")"; done < <(ldd /usr/bin/strace | awk '/=> \/.* \(/ {print $3} /^[[:space:]]*\/.* \(/ {print $1}')
args=(--die-with-parent --unshare-all --share-net --dir /bin --dir /lib64 --dir /etc --dir /project --proc /proc --dev /dev --tmpfs /tmp)
args+=(--ro-bind "$bundle" /opt/umr --ro-bind "$bundle/lib/ld-linux-x86-64.so.2" /lib64/ld-linux-x86-64.so.2 --bind "$audit" "$audit")
while IFS=$'\t' read -r mode path target; do
 [[ -n $mode && $mode != \#* ]] || continue
 [[ $path == /* ]] || { echo 'Mount paths must be absolute' >&2; exit 2; }
 target=${target:-$path}
 [[ $target == /* ]] || exit 2
 case "$mode" in ro) args+=(--ro-bind "$path" "$target");; rw) args+=(--bind "$path" "$target");; *) exit 2;; esac
done < "$mounts"
# Driver implementation is supplied by the host, not copied from a different GPU.
for device in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do
 [[ ! -e $device ]] || args+=(--dev-bind "$device" "$device")
done
mapfile -t drivers < <(ldconfig -p | awk '/libEGL|libGL|libOpenGL|libnvidia|libcuda/ {if ($0 ~ /x86-64/) print $NF}' | sort -u)
for lib in "${drivers[@]}"; do args+=(--ro-bind "$lib" "/driver/$(basename "$lib")"); done
while IFS= read -r lib; do
 [[ $lib != *libpython* ]] || exit 1
 args+=(--ro-bind "$lib" "/driver/$(basename "$lib")")
done < <(ldd "${drivers[@]}" 2>/dev/null | awk '/=> \/.* \(/ {print $3}' | sort -u)
args+=(--ro-bind /usr/share/glvnd/egl_vendor.d /usr/share/glvnd/egl_vendor.d)
args+=(--chdir "$audit" --clearenv --setenv PATH /opt/umr/bin --setenv HOME "$audit" --setenv LD_LIBRARY_PATH /driver --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv UMR_BATCH_PROFILE 1)
for key in UMR_VISER_TEST_PORT UMR_VISER_TEST_STOP UMR_SOMA_ASSETS_PATH UMR_SOMA_SMPLX_ASSETS_PATH UMR_SOMA_DEVICE CUDA_VISIBLE_DEVICES; do
 # Preserve an explicitly empty CUDA_VISIBLE_DEVICES (CPU-only test), too.
 [[ ! -v $key ]] || args+=(--setenv "$key" "${!key}")
done
# strace's own loader closure is separate from the product's audited closure.
bwrap "${args[@]}" /lib64/ld-linux-x86-64.so.2 --library-path "$audit/tools/lib" "$audit/tools/strace" -f -e trace=execve,openat -o "$audit/runtime.trace" /opt/umr/bin/umr-native "$@" > "$audit/runtime.log" 2>&1
if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+|site-packages.*= [0-9]+|/\.venv/.*= [0-9]+' "$audit/runtime.trace"; then
 echo 'Runtime accessed Python/venv' >&2; exit 1
fi
printf '%s\n' 'Relocated native bundle completed in isolated filesystem'
