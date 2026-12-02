#!/usr/bin/env bash
# Deployment verification tooling, not the runtime entrypoint.
set -euo pipefail
build=$(realpath "$1")
venv=$(realpath "$2")
stage=$(realpath -m "$3")
mkdir -p "$stage/bin" "$stage/lib" "$stage/evidence"
for name in umr-probe-mujoco umr-probe-aten; do
  cp "$build/$name" "$stage/bin/"
  ldd "$build/$name" > "$stage/evidence/$name.ldd.txt"
  while IFS= read -r lib; do
    case "$lib" in "$venv"/*) cp -L --reflink=auto "$lib" "$stage/lib/" ;; esac
  done < <(awk '/=> \/.* \(/ {print $3}' "$stage/evidence/$name.ldd.txt")
done
# The original venv is inaccessible inside this mount namespace. Native libs
# copied above are the only allowed dependency route. No environment activation.
for name in umr-probe-mujoco umr-probe-aten; do
  bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$venv" --bind "$stage/evidence" "$stage/evidence" \
    --setenv PATH /nonexistent --unsetenv PYTHONPATH --unsetenv PYTHONHOME \
    --setenv LD_LIBRARY_PATH "$stage/lib" \
    /usr/bin/strace -f -e trace=execve,openat -o "$stage/evidence/$name.strace.txt" \
    "$stage/bin/$name" > "$stage/evidence/$name.stdout.txt" 2>&1
  if grep -E 'execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+' "$stage/evidence/$name.strace.txt"; then
    echo "Unexpected Python dependency" >&2; exit 1
  fi
  cat "$stage/evidence/$name.stdout.txt"
done
sha256sum "$stage/bin/"* "$stage/lib/"* > "$stage/evidence/sha256.txt"
