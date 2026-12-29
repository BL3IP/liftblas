#!/bin/sh
# SPDX-License-Identifier: BSD-3-Clause
# table.sh RESULT: turns a raw file of measure.sh into the tables for the README
sed -n 's/^# \(model\|kernel\|driver\|CPU library\|LiftBLAS\): /\1: /p' "$1" | sed 's/$/  /'
awk '/^# [SD]GEMM/ { print "\n" substr($2, 1, 5) ":" }
	/^ *m +n +k / { print "\n| m x n x k | CPU, ms | GPU, ms | CPU, TFLOPS | GPU, TFLOPS | GPU is faster by | default |\n|---|---|---|---|---|---|---|" }
	/^ *[0-9]/ { printf "| %d x %d x %d | %.2f | %.2f | %.2f | %.2f | %.2f | %s |\n", $1, $2, $3, $4, $5, $6 / 1000, $7 / 1000, $8, $10 }' "$1"
