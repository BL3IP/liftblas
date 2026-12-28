#!/bin/sh
# run.sh LIBRARY: all tests with this build of the library. Without a usable Vulkan device only the way to the CPU is tested.
[ "$(uname)" = Linux ] || { echo "Linux only. On macOS these tests are suspected of a kernel panic in the GPU driver." >&2; exit 1; }
cd "$(dirname "$0")/.." || exit 1
library=$PWD/$1 bad=0
with() { env LD_PRELOAD="$library" "$@"; }
result() { if [ "$1" -eq 0 ]; then echo "ok      $2"; else echo "FAILED  $2"; bad=1; fi; }
out=$(mktemp -d) || exit 1
trap 'rm -rf "$out"' EXIT

with LIFTBLAS=force LIFTBLAS_VERBOSE=1 build/compare > "$out/gpu" 2>&1
result $? "all options and random shapes, LIFTBLAS=force"
cat "$out/gpu"
gpu=$(sed -n 's/^liftblas: \([0-9]*\) products on the GPU, 0 came back.*/\1/p' "$out/gpu")
if [ "${gpu:-0}" -gt 0 ]; then have=1; else have=0; echo "NO GPU: the tests below only show the way to the CPU"; fi
[ "$NEED_GPU" = 1 ] && { [ $have = 1 ]; result $? "a Vulkan device was used"; }

with LIFTBLAS=force LIFTBLAS_MAX_MEMORY=1 build/compare 2 > /dev/null 2>&1; result $? "the same with 1 MiB of GPU memory"
with LIFTBLAS=off build/compare 3 > /dev/null 2>&1; result $? "the same with LIFTBLAS=off"
with LIFTBLAS=auto build/compare 4 > /dev/null 2>&1; result $? "the same with LIFTBLAS=auto"
with LIFTBLAS=force VK_DRIVER_FILES=/nonexistent build/compare 5 > /dev/null 2>&1; result $? "the same without a Vulkan driver"

build/errors > "$out/errors.cpu" 2>&1
with LIFTBLAS=force build/errors > "$out/errors.gpu" 2>&1
cmp "$out/errors.cpu" "$out/errors.gpu"; result $? "wrong arguments: same messages and results as the CPU library"

with LIFTBLAS=force OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 build/process > "$out/process" 2>&1; result $? "threads, fork and exit"
cat "$out/process"
if [ $have = 1 ] && ! grep -q SKIPPED "$out/process"; then
	with LIFTBLAS=force LIFTBLAS_VERBOSE=2 LIFTBLAS_MAX_MEMORY=1 LD_LIBRARY_PATH="$PWD/build/fault_loader${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
		REAL_VULKAN="${REAL_VULKAN:-$(ldconfig -p | sed -n 's/.*libvulkan.so.1 .*=> //p' | head -1)}" build/fault > "$out/fault" 2> "$out/blocks"
	result $? "every Vulkan call fails once"
	cat "$out/fault"
	# The product with 1100 columns: how many were finished when the CPU took over, and how often. Each number of blocks must appear.
	sed -n 's/^liftblas: 420 x 1100 x 100: \([0-9]*\) of .*/\1/p' "$out/blocks" | sort -n | uniq -c > "$out/taken"
	echo "columns finished by the GPU before the CPU took over (times, columns):"
	cat "$out/taken"
	[ "$(wc -l < "$out/taken")" -ge 4 ]; result $? "a failure after every block of columns"
fi
exit $bad
