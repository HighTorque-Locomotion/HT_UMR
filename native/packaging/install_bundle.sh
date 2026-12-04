#!/usr/bin/env bash
# Developer packaging only. The installed entrypoint is an ELF executable.
# Usage: install_bundle.sh BINARY NATIVE_SOURCE WARP_ROOT COACD_SO USD_PREFIX FFMPEG DEST [GPU_CUBIN]
set -euo pipefail
[[ $# == 7 || $# == 8 ]] || { echo 'Expected BINARY NATIVE_SOURCE WARP_ROOT COACD_SO USD_PREFIX FFMPEG DEST [GPU_CUBIN]' >&2; exit 2; }
binary=$(realpath "$1"); source=$(realpath "$2"); warp=$(realpath "$3")
coacd=$(realpath "$4"); usd=$(realpath "$5"); ffmpeg=$(realpath "$6"); dest=$(realpath -m "$7")
patch=${PATCHELF:-patchelf}
command -v "$patch" >/dev/null
[[ ! -e "$dest" ]] || { echo "Refusing to overwrite existing bundle: $dest" >&2; exit 1; }
mkdir -p "$dest/bin" "$dest/lib" "$dest/share/umr" "$dest/audit"
cp -L "$binary" "$dest/bin/umr-native"
cp -L "$ffmpeg" "$dest/bin/ffmpeg"
cp -a "$source/assets/viser-1.1.1" "$dest/share/umr/"
cp -a "$source/reference/soma_warp" "$dest/share/umr/"
if [[ $# == 8 ]]; then
 cubin=$(realpath "$8")
 readelf -h "$cubin" >/dev/null
 mkdir -p "$dest/share/umr/cuda"
 cp -L "$cubin" "$dest/share/umr/cuda/normal_jacobian.cubin"
 printf '%s\t%s\n' "$(sha256sum "$cubin" | cut -d' ' -f1)" "$cubin" > "$dest/audit/cubin-source.tsv"
fi
mkdir -p "$dest/share/umr/warp/bin"
cp -L "$warp/bin/warp.so" "$warp/bin/warp-clang.so" "$dest/share/umr/warp/bin/"
cp -a "$warp/native" "$dest/share/umr/warp/"
mkdir -p "$dest/lib/usd"
# USD schema code-generation templates are build tooling, not runtime plugins.
rsync -a --exclude=codegenTemplates "$usd/lib/usd/" "$dest/lib/usd/"
# Only native binaries/resources are packaged; no vendor Python package trees.
if find "$dest" -type f \( -name '*.py' -o -name '*.pyc' -o -name 'libpython*' \) | grep -q .; then
 echo 'Python file in native bundle' >&2; exit 1
fi
declare -A copied
copy_library() {
 local lib=$1 base
 base=$(basename "$lib")
 case "$base" in
  libcuda.so*|libnvidia-*.so*|libGLX_nvidia.so*|libEGL_nvidia.so*)
   printf '%s\t%s\t%s\n' "$base" "$(sha256sum "$lib" | cut -d' ' -f1)" "$lib" >> "$dest/audit/host-driver-requirements.tsv"
   return;;
 esac
 case "$base" in libpython*|*_C.cpython*|*.cpython-*) echo "Python module dependency: $lib" >&2; exit 1;; esac
 readelf -h "$lib" >/dev/null
 if [[ -n ${copied[$base]:-} ]]; then
  cmp -s "$lib" "${copied[$base]}" || { echo "Conflicting native libraries named $base" >&2; exit 1; }
  return
 fi
 copied[$base]=$lib
 cp -L "$lib" "$dest/lib/$base"
 printf '%s\t%s\t%s\n' "$base" "$(sha256sum "$lib" | cut -d' ' -f1)" "$lib" >> "$dest/audit/library-sources.tsv"
}
roots=("$binary" "$ffmpeg" "$coacd" "$warp/bin/warp.so" "$warp/bin/warp-clang.so")
# cuDNN and NVRTC components are loaded dynamically, outside DT_NEEDED.
cudnn=$(ldd "$binary" | awk '/libcudnn.so/ {print $3; exit}')
nvrtc=$(ldd "$binary" | awk '/libnvrtc.so/ {print $3; exit}')
if [[ -n $cudnn ]]; then
 for lib in "$(dirname "$cudnn")"/libcudnn*.so*; do roots+=("$lib"); done
fi
if [[ -n $nvrtc ]]; then
 for lib in "$(dirname "$nvrtc")"/libnvrtc-builtins*.so*; do roots+=("$lib"); done
fi
copy_library "$coacd"
for lib in "${roots[@]}"; do
 [[ $lib == "$binary" || $lib == "$ffmpeg" || $lib == "$warp/bin/warp.so" || $lib == "$warp/bin/warp-clang.so" ]] || copy_library "$lib"
 ldd "$lib" > "$dest/audit/ldd-current.txt" 2>&1 || true
 if grep -q 'not found' "$dest/audit/ldd-current.txt"; then cat "$dest/audit/ldd-current.txt" >&2; exit 1; fi
 while IFS= read -r dependency; do copy_library "$dependency"; done < <(awk '/=> \/.* \(/ {print $3} /^[[:space:]]*\/.* \(/ {print $1}' "$dest/audit/ldd-current.txt")
done
rm "$dest/audit/ldd-current.txt"
# Remove development absolute RPATHs, including transitive vendor locations.
for lib in "$dest"/lib/*.so*; do
 # The ELF interpreter has no dependencies; rewriting it breaks self-relocation.
 [[ $(basename "$lib") == ld-linux* ]] && continue
 "$patch" --force-rpath --set-rpath '$ORIGIN' "$lib"
done
for lib in "$dest"/share/umr/warp/bin/*.so; do "$patch" --force-rpath --set-rpath '$ORIGIN/../../../../lib' "$lib"; done
"$patch" --force-rpath --set-rpath '$ORIGIN/../lib' "$dest/bin/umr-native"
# Imageio FFmpeg builds vary; patch only when this binary has dynamic dependencies.
if readelf -d "$dest/bin/ffmpeg" | grep -q '(NEEDED)'; then "$patch" --force-rpath --set-rpath '$ORIGIN/../lib' "$dest/bin/ffmpeg"; fi
ldd "$dest/bin/umr-native" > "$dest/audit/installed-ldd.txt"
if grep -E 'not found|/\.venv/|site-packages|libpython' "$dest/audit/installed-ldd.txt"; then echo 'Invalid runtime closure' >&2; exit 1; fi
printf '%s\n' "$("$patch" --version)" > "$dest/audit/patchelf-version.txt"
(cd "$dest" && find bin lib share -type f -print0 | sort -z | xargs -0 sha256sum > audit/SHA256SUMS)
printf '%s\n' 'native dependency closure assembled; workflow acceptance is separate' > "$dest/READY"
printf '%s\n' "Native bundle: $dest" 'Model/robot/input assets are supplied separately; NVIDIA kernel driver stays host-owned.'
