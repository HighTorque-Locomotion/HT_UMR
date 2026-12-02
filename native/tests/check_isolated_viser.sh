#!/usr/bin/env bash
# Adapter for the WebSocket differential oracle: expose only native ELF closure,
# browser asset, the two input files, and writable protocol-test output.
set -euo pipefail
binary=$(realpath "${UMR_ISOLATED_VISER_BINARY:?}")
ffmpeg=$(realpath "${IMAGEIO_FFMPEG_EXE:?}")
command=("$@")
mounts=()
if [[ "$1" == view ]]; then
 for ((i=0; i<${#command[@]}; ++i)); do
  case "${command[i]}" in
   --root) root=$(realpath "${command[i+1]}"); command[i+1]=/project;;
   --result-dir) folder=$(realpath "${command[i+1]}");;
   --robot-xml) xml=$(realpath "${command[i+1]}");;
  esac
 done
 # The capture fixture directory contains only NPZ/XML and test logs; native
 # input processing uses the public folder workflow, without preconversion.
 mounts+=(--bind "$folder" "$folder" --ro-bind "$xml" "$xml" --dir /project)
else
 xml=$(realpath "$1"); motion=$(realpath "$2"); root=$(realpath "$3")
 mounts+=(--ro-bind "$xml" "$xml" --ro-bind "$motion" "$motion")
fi
output=$(dirname "${UMR_VISER_TEST_PORT:?}")
args=(--die-with-parent --unshare-all --share-net --dir /bin --dir /runtime/lib --dir /lib64 --proc /proc --dev /dev --tmpfs /tmp)
args+=(--ro-bind "$binary" /bin/viewer --ro-bind "$ffmpeg" /bin/ffmpeg --ro-bind /usr/bin/strace /bin/strace)
mapfile -t libs < <(ldd "$binary" "$ffmpeg" /usr/bin/strace 2>/dev/null | awk '/=> \/.* \(/ {print $3} /^[[:space:]]*\/.* \(/ {print $1}' | sort -u)
for lib in "${libs[@]}"; do
 base=$(basename "$lib")
 case "$base" in libpython*) echo "Python ELF dependency: $lib" >&2; exit 1;; esac
 readelf -h "$lib" >/dev/null
 args+=(--ro-bind "$lib" "/runtime/lib/$base")
 case "$base" in ld-linux*) args+=(--ro-bind "$lib" "/lib64/$base");; esac
done
args+=("${mounts[@]}" --ro-bind "$root/native/assets/viser-1.1.1" /browser --bind "$output" "$output" --chdir "$output" --clearenv --setenv PATH /bin --setenv HOME "$output" --setenv LD_LIBRARY_PATH /runtime/lib --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv IMAGEIO_FFMPEG_EXE /bin/ffmpeg --setenv UMR_VISER_CLIENT_ROOT /browser --setenv UMR_VISER_TEST_PORT "$UMR_VISER_TEST_PORT" --setenv UMR_VISER_TEST_STOP "$UMR_VISER_TEST_STOP")
bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o "$output/runtime.trace" /bin/viewer "${command[@]}"
if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+' "$output/runtime.trace"; then
 echo 'Unexpected Python access' >&2; exit 1
fi
printf '%s\n' 'Native Viser and capture ran in ELF-only filesystem without Python'
