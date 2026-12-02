#!/usr/bin/env bash
# Render/encode through native entrypoint with ELF-only executables/libraries.
set -euo pipefail
binary=$(realpath "$1")
ffmpeg=$(realpath "$2")
input=$(realpath "$3")
assets=$(realpath "$4")
xml=$(realpath "$5")
output=$(realpath -m "$6")
mkdir -p "$output"
args=(--die-with-parent --unshare-all --dir /bin --dir /runtime --dir /runtime/lib --dir /lib64 --proc /proc --dev /dev --tmpfs /tmp)
args+=(--ro-bind "$binary" /bin/umr-native --ro-bind "$ffmpeg" /bin/ffmpeg --ro-bind /usr/bin/strace /bin/strace)
mapfile -t libs < <(ldd "$binary" "$ffmpeg" /usr/bin/strace 2>/dev/null | awk '/=> \/.* \(/ {print $3} /^[[:space:]]*\/.* \(/ {print $1}' | sort -u)
for lib in "${libs[@]}"; do
 base=$(basename "$lib")
 case "$base" in libpython*) echo "Python ELF dependency: $lib" >&2; exit 1;; esac
 readelf -h "$lib" >/dev/null
 args+=(--ro-bind "$lib" "/runtime/lib/$base")
 case "$base" in ld-linux*) args+=(--ro-bind "$lib" "/lib64/$base");; esac
done
# EGL vendors and drivers are dlopened rather than direct executable dependencies.
mapfile -t graphics < <(ldconfig -p | awk '/libEGL|libGL|libOpenGL|libnvidia|libcuda/ {if ($0 ~ /x86-64/) print $NF}' | sort -u)
for lib in "${graphics[@]}"; do
 readelf -h "$lib" >/dev/null
 args+=(--ro-bind "$lib" "/runtime/lib/$(basename "$lib")")
done
mapfile -t indirect < <(ldd "${graphics[@]}" 2>/dev/null | awk '/=> \/.* \(/ {print $3}' | sort -u)
for lib in "${indirect[@]}"; do
 case "$lib" in *libpython*) exit 1;; esac
 args+=(--ro-bind "$lib" "/runtime/lib/$(basename "$lib")")
done
args+=(--ro-bind /usr/share/glvnd/egl_vendor.d /usr/share/glvnd/egl_vendor.d)
for device in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do
 [[ ! -e "$device" ]] || args+=(--dev-bind "$device" "$device")
done
args+=(--ro-bind "$input" /input.npz --ro-bind "$assets" "$assets" --bind "$output" /output --chdir /output --clearenv --setenv PATH /bin --setenv LD_LIBRARY_PATH /runtime/lib --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv IMAGEIO_FFMPEG_EXE /bin/ffmpeg --setenv HOME /output)
bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o /output/view.trace /bin/umr-native view --root /output --result /input.npz --robot-xml "$xml" --record-video /output/native.mp4 --record-width 320 --record-height 240 --end 4 > "$output/view.log" 2>&1
if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+' "$output/view.trace"; then
 echo 'Unexpected Python access' >&2; exit 1
fi
printf '%s\n' 'Native video rendered and encoded in ELF-only filesystem without Python'
