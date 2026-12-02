#!/usr/bin/env bash
# Exercise window viewer with ELF-only runtime on a caller-provided isolated X display.
set -euo pipefail
binary=$(realpath "$1")
ffmpeg=$(realpath "$2")
input=$(realpath "$3")
assets=$(realpath "$4")
xml=$(realpath "$5")
output=$(realpath -m "$6")
backend=${7:-glfw-ui}
display=${DISPLAY:?Set isolated X display}
display_number=${display#:}
display_number=${display_number%%.*}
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
# Mesa window renderer loads DRI drivers dynamically. Bind their ELF closure only.
for lib in /usr/lib/x86_64-linux-gnu/dri/swrast_dri.so; do
 [[ ! -e "$lib" ]] || args+=(--ro-bind "$lib" "$lib")
 while read -r dependency; do
  [[ -z "$dependency" ]] && continue
  case "$dependency" in *libpython*) exit 1;; esac
  readelf -h "$dependency" >/dev/null
  args+=(--ro-bind "$dependency" "/runtime/lib/$(basename "$dependency")")
 done < <(ldd "$lib" | awk '/=> \/.* \(/ {print $3}')
done
args+=(--ro-bind /usr/share/glvnd/egl_vendor.d /usr/share/glvnd/egl_vendor.d)
args+=(--ro-bind "/tmp/.X11-unix/X$display_number" "/tmp/.X11-unix/X$display_number")
for device in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do
 [[ ! -e "$device" ]] || args+=(--dev-bind "$device" "$device")
done
args+=(--ro-bind "$input" /input.npz --ro-bind "$assets" "$assets" --bind "$output" /output --chdir /output --clearenv --setenv PATH /bin --setenv LD_LIBRARY_PATH /runtime/lib --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv IMAGEIO_FFMPEG_EXE /bin/ffmpeg --setenv HOME /output --setenv DISPLAY "$display" --setenv UMR_VIEW_UI_TEST_FRAMES 3 --setenv UMR_VIEW_PASSIVE_TEST_FRAMES 3 --setenv UMR_VIEW_UI_AUDIT /output/glfw.json --setenv UMR_VIEW_PASSIVE_AUDIT /output/passive.json)
bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o /output/view.trace /bin/umr-native view --root /output --result /input.npz --robot-xml "$xml" --viewer-backend "$backend" --ui-window-width 800 --ui-window-height 600 --end 4 > "$output/view.log" 2>&1
if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+' "$output/view.trace"; then
 echo 'Unexpected Python access' >&2; exit 1
fi
printf '%s\n' 'Native window viewer ran in ELF-only filesystem without Python'
