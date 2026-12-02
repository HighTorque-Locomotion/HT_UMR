#!/usr/bin/env bash
set -euo pipefail
binary=$(realpath "$1"); root=$(realpath "$2"); mapping=$(realpath "$3"); report=$(realpath "$4"); slots=$(realpath "$5"); profile=$(realpath "$6"); assets=$(realpath "$7"); output=$(realpath -m "$8")
mkdir -p "$output"
args=(--die-with-parent --unshare-all --dir /bin --dir /runtime/lib --dir /lib64 --proc /proc --dev /dev --tmpfs /tmp)
args+=(--ro-bind "$binary" /bin/umr-native --ro-bind /usr/bin/strace /bin/strace)
mapfile -t libs < <(ldd "$binary" /usr/bin/strace | awk '/=> \/.* \(/ {print $3} /^[[:space:]]*\/.* \(/ {print $1}' | sort -u)
for lib in "${libs[@]}"; do
 base=$(basename "$lib"); case "$base" in libpython*) exit 1;; esac
 readelf -h "$lib" >/dev/null
 args+=(--ro-bind "$lib" "/runtime/lib/$base")
 case "$base" in ld-linux*) args+=(--ro-bind "$lib" "/lib64/$base");; esac
done
for file in "$mapping" "$report" "$slots" "$profile" "$assets"; do args+=(--ro-bind "$file" "$file"); done
args+=(--bind "$output" "$output" --chdir "$output" --clearenv --setenv PATH /bin --setenv LD_LIBRARY_PATH /runtime/lib --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv HOME "$output")
bwrap "${args[@]}" /bin/strace -f -e trace=execve,openat -o "$output/prepare.trace" /bin/umr-native prepare-regions --root "$root" --mapping "$mapping" --mapping-report "$report" --slots "$slots" --profile "$profile" --out "$output/prepared" >"$output/prepare.log" 2>&1
if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+' "$output/prepare.trace"; then exit 1; fi
printf '%s\n' 'Native PiPlus region preparation completed without Python'
