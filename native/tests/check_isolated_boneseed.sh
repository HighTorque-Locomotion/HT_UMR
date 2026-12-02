#!/usr/bin/env bash
# Complete raw BONES-SEED retarget, including cold native Warp compilation.
set -euo pipefail
binary=$(realpath "$1")
root=$(realpath "$2")
fixture=$(realpath "$3")
assets=$(realpath "$4")
warp_bundle=$(realpath "$5")
sources=$(realpath "$6")
robot_assets=$(realpath "$7")
output=$(realpath -m "$8")
mkdir -p "$output"
cp -a "$robot_assets" "$output/robot_assets"
args=(--die-with-parent --unshare-all --dir /bin --dir /runtime/lib --dir /lib64 --proc /proc --dev /dev --tmpfs /tmp)
args+=(--ro-bind "$binary" /bin/umr-native --ro-bind /usr/bin/strace /bin/strace)
mapfile -t libs < <(ldd "$binary" "$warp_bundle/bin/warp.so" "$warp_bundle/bin/warp-clang.so" /usr/bin/strace | awk '/=> \/.* \(/ {print $3} /^[[:space:]]*\/.* \(/ {print $1}' | sort -u)
for lib in "${libs[@]}"; do
 base=$(basename "$lib")
 case "$base" in libpython*) echo "Python ELF dependency: $lib" >&2; exit 1;; esac
 readelf -h "$lib" >/dev/null
 args+=(--ro-bind "$lib" "/runtime/lib/$base")
 case "$base" in ld-linux*) args+=(--ro-bind "$lib" "/lib64/$base");; esac
done
for lib in "$warp_bundle"/bin/*.so; do args+=(--ro-bind "$lib" "/warp/bin/$(basename "$lib")"); done
if find "$warp_bundle/native" -type f \( -name '*.py' -o -name '*.pyc' \) | grep -q .; then exit 1; fi
args+=(--ro-bind "$warp_bundle/native" /warp/native --ro-bind "$sources" /sources --ro-bind "$assets" "$assets")
args+=(--ro-bind "$fixture" "$fixture" --bind "$output/robot_assets" "$robot_assets" --ro-bind "$root/robot_configs" "$root/robot_configs" --ro-bind "$root/assets" "$root/assets" --bind "$output" /output)
args+=(--chdir /output --clearenv --setenv PATH /bin --setenv LD_LIBRARY_PATH /runtime/lib --setenv HOME /output --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv UMR_SOMA_DEVICE cpu --setenv UMR_SOMA_ASSETS_PATH "$assets" --setenv UMR_WARP_ROOT /warp --setenv UMR_WARP_SOURCES /sources --setenv UMR_WARP_CACHE /output/cold_warp_cache)
bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o /output/runtime.trace /bin/umr-native retarget --root "$root" --config "$fixture/config.json" --slots "$fixture/slots.npz" --out /output/result.npz > "$output/runtime.log" 2>&1
if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+' "$output/runtime.trace"; then echo 'Unexpected Python access' >&2; exit 1; fi
printf '%s\n' 'Raw BONES-SEED native retarget completed without Python in filesystem'
