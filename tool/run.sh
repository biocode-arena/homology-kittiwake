#!/bin/sh
# usage: run.sh <queries.faa> <db.faa> <out.tsv> <threads>
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ ! -x "$DIR/kittiwake_scalar" ]; then sh "$DIR/build.sh" 1>&2; fi
BIN="$DIR/kittiwake_scalar"
if [ -x "$DIR/kittiwake_avx2" ] && "$DIR/kittiwake_avx2" --selftest >/dev/null 2>&1; then
  BIN="$DIR/kittiwake_avx2"
fi
exec "$BIN" "$1" "$2" "$3" "${4:-8}"
