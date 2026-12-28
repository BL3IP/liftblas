#!/bin/sh
# SPDX-License-Identifier: BSD-3-Clause
# numpy_turns.sh LIBRARY SIZE PRODUCTS TURNS: does a program lose time with LiftBLAS if its products stay on the CPU?
# Takes turns: without the library, with it but switched off, with it as usual. Prints every turn and the medians.
cd "$(dirname "$0")/.." || exit 1
library=$PWD/$1 size=$2 products=$3 turns=$4
one() { way=$1; shift; env "$@" python3 tools/numpy_time.py "$size" "$products" | awk -v w="$way" '/products/ {print w, $6}'; }
echo "# numpy, $products products of $size x $size, seconds, $turns turns"
for turn in $(seq "$turns"); do
	one without LIFTBLAS=off
	one switched-off LD_PRELOAD="$library" LIFTBLAS=off
	one with LD_PRELOAD="$library"
done | awk '{t[$1] = t[$1] " " $2} END {for (w in t) print w t[w]}' | while read -r way times; do
	echo "$way: $times   median $(echo "$times" | tr ' ' '\n' | sort -n | awk '{x[NR] = $1} END {print x[int((NR + 1) / 2)]}')"
done
