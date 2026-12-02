#!/usr/bin/env bash
# Build portmap.so (committed next to this script; the eval job mounts the
# committed binary, so it does not need a compiler) and check it needs no libc
# symbol newer than glibc 2.34. Every TB Lite port task image has glibc >= 2.35.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
gcc -O2 -fPIC -shared -Wall -Wextra -Werror -fno-stack-protector -o portmap.so portmap.c -ldl
strip --strip-unneeded portmap.so
max=$(objdump -T portmap.so | grep -oE 'GLIBC_[0-9]+\.[0-9]+' | sort -t. -k2 -n -u | tail -1)
echo "portmap.so: newest glibc symbol version $max"
case "$max" in
    GLIBC_2.[0-9]|GLIBC_2.[12][0-9]|GLIBC_2.3[0-4]) ;;
    *) echo "error: portmap.so needs $max; it must load on glibc 2.34" >&2; exit 1 ;;
esac
