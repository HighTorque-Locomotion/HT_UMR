#!/usr/bin/env bash
set -euo pipefail
pattern='execve\(.*python|libpython.*= [0-9]+|\.py[c]?".*= [0-9]+'
for event in 'execve("/usr/bin/python3", ["python3"], 0) = 0' 'openat(AT_FDCWD, "/x/libpython3.12.so", O_RDONLY) = 3' 'openat(AT_FDCWD, "/x/module.py", O_RDONLY) = 3'; do
  printf '%s\n' "$event" | grep -Eq "$pattern"
done
for event in 'execve("/bin/umr-native", [], 0) = 0' 'openat(AT_FDCWD, "/x/libpython3.12.so", O_RDONLY) = -1 ENOENT'; do
  if printf '%s\n' "$event" | grep -Eq "$pattern"; then exit 1; fi
done
