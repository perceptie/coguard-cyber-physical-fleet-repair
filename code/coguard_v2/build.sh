#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp ./lib_coguard_v2.XXXXXX)
trap 'rm -f "$tmp"' EXIT
"${CXX:-g++}" -std=c++17 -O3 -shared -fPIC -ffp-contract=off native_core.cpp -o "$tmp"
chmod 755 "$tmp"
mv "$tmp" lib_coguard_v2.so
