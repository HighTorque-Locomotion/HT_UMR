#!/usr/bin/env bash
# Cold native Warp compiler + raw vendor MHR model, with no Python filesystem.
set -euo pipefail
binary=$(realpath "$1")
assets=$(realpath "$2")
warp_bundle=$(realpath "$3")
sources=$(realpath "$4")
input=$(realpath "$5")
output=$(realpath -m "$6")
lod=${7:-low}
device=${8:-cpu}
mkdir -p "$output"
args=(--die-with-parent --unshare-all --dir /bin --dir /runtime --dir /runtime/lib --dir /lib64 --proc /proc --dev /dev --tmpfs /tmp)
args+=(--ro-bind "$binary" /bin/umr-test-soma-mhr-body --ro-bind /usr/bin/strace /bin/strace)
mapfile -t libs < <(ldd "$binary" "$warp_bundle/bin/warp.so" "$warp_bundle/bin/warp-clang.so" /usr/bin/strace | awk '/=> \/.* \(/ {print $3} /^[[:space:]]*\/.* \(/ {print $1}' | sort -u)
for lib in "${libs[@]}"; do
 base=$(basename "$lib")
 case "$base" in libpython*) echo "Python ELF dependency: $lib" >&2; exit 1;; esac
 readelf -h "$lib" >/dev/null
 args+=(--ro-bind "$lib" "/runtime/lib/$base")
 case "$base" in ld-linux*) args+=(--ro-bind "$lib" "/lib64/$base");; esac
done
for lib in "$warp_bundle"/bin/*.so; do
 readelf -h "$lib" >/dev/null
 args+=(--ro-bind "$lib" "/warp/bin/$(basename "$lib")")
done
# Only C/C++ headers and native compiler resources are exposed, never warp Python.
if find "$warp_bundle/native" -type f \( -name '*.py' -o -name '*.pyc' \) | grep -q .; then
 echo 'Unexpected Python file in native Warp headers' >&2; exit 1
fi
args+=(--ro-bind "$warp_bundle/native" /warp/native --ro-bind "$sources" /sources --ro-bind "$assets" /assets --ro-bind "$input" /input.npz --bind "$output" /audit)
if [[ "$device" != cpu ]]; then
 for node in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do args+=(--dev-bind "$node" "$node"); done
 mapfile -t drivers < <(ldconfig -p | awk '/libcuda.so.1 |libnvidia-ptxjitcompiler.so.1 |libnvidia-nvvm.so.4 / {if ($0 ~ /x86-64/) print $NF}')
 for lib in "${drivers[@]}"; do args+=(--ro-bind "$lib" "/runtime/lib/$(basename "$lib")"); done
fi
args+=(--chdir /audit --clearenv --setenv PATH /bin --setenv LD_LIBRARY_PATH /runtime/lib --setenv HOME /audit --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1)
bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o /audit/runtime.trace /bin/umr-test-soma-mhr-body /assets "$lod" "$device" /warp /sources /audit/cold_warp_cache /input.npz /audit/result.npz > "$output/runtime.log" 2>&1
if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+' "$output/runtime.trace"; then
 echo 'Unexpected Python access' >&2; exit 1
fi
printf '%s\n' 'Native SOMA MHR + cold Warp compiler completed without Python in filesystem'
