#!/bin/sh
# SPDX-License-Identifier: BSD-3-Clause
# run.sh LIBRARY: all tests with this build of the library. Without a usable Vulkan device only the way to the CPU is tested.
# Injected faults, and forks and exits during a job, only run with a software driver: on a real GPU they may stop the computer.
[ "$(uname)" = Linux ] || { echo "Linux only. On macOS these tests are suspected of a kernel panic in the GPU driver." >&2; exit 1; }
cd "$(dirname "$0")/.." || exit 1
library=$PWD/$1 bad=0
with() { env LD_PRELOAD="$library" "$@"; }
result() { if [ "$1" -eq 0 ]; then echo "ok      $2"; else echo "FAILED  $2"; bad=1; fi; }
# check NAME COMMAND...: prints the end of the output if it fails
check() { name=$1; shift; "$@" > "$out/last" 2>&1; rc=$?; result $rc "$name"; [ $rc = 0 ] || tail -8 "$out/last"; }
gpu_products() { sed -n 's/^liftblas: \([0-9]*\) products on the GPU, \([0-9]*\) came back.*/\1 \2/p' "$1"; }
out=$(mktemp -d) || exit 1
trap 'rm -rf "$out"' EXIT

with LIFTBLAS=force LIFTBLAS_VERBOSE=1 build/compare > "$out/gpu" 2>&1
result $? "all options and random shapes, LIFTBLAS=force"
cat "$out/gpu"
device=$(sed -n 's/^liftblas: \(.*\), started in .*/\1/p' "$out/gpu")
if [ -n "$device" ]; then
	set -- $(gpu_products "$out/gpu")
	[ "${1:-0}" -gt 0 ] && [ "${2:-1}" -eq 0 ]; result $? "the GPU did all of them, none came back"
else
	echo "NO GPU: the tests below only show the way to the CPU"
	[ "$NEED_GPU" != 1 ]; result $? "a GPU is there, or is not asked for"
fi

check "the same with 1 MiB of GPU memory" with LIFTBLAS=force LIFTBLAS_MAX_MEMORY=1 build/compare 2
check "the same with LIFTBLAS=off" with LIFTBLAS=off build/compare 3
check "the same with LIFTBLAS=auto" with LIFTBLAS=auto LIFTBLAS_PROFILE=/nonexistent build/compare 4
check "the same without a Vulkan driver" with LIFTBLAS=force VK_DRIVER_FILES=/nonexistent build/compare 5

build/errors > "$out/errors.cpu" 2>&1
with LIFTBLAS=force build/errors > "$out/errors.gpu" 2>&1
check "wrong arguments: same messages and results as the CPU library" cmp "$out/errors.cpu" "$out/errors.gpu"

# Only subnormal numbers and the sign of zero may differ (see the README).
cpu=$(ldd build/numbers | awk '/blas/ {print $3; exit}')
with LIFTBLAS=force build/numbers "$cpu" > "$out/numbers"; result $? "special numbers"
cat "$out/numbers"
! grep differs "$out/numbers" | grep -vE "subnormal|minus zero"; result $? "only subnormal numbers and the sign of zero differ"

with LIFTBLAS=force OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 build/process > "$out/process" 2>&1; result $? "threads, fork and exit"
cat "$out/process"

[ -n "$device" ] || exit $bad
check "loaded by a thread: only the main thread starts Vulkan" env LIFTBLAS=force build/worker "$library"
software=1; grep -q SKIPPED "$out/process" && software=0
faulty() { with LIFTBLAS_MAX_MEMORY=1 LD_LIBRARY_PATH="$PWD/build/fault_loader${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" REAL_VULKAN="$real" "$@"; }
real=${REAL_VULKAN:-$(ldconfig -p | sed -n 's/.*libvulkan.so.1 .*=> //p' | head -1)}

# LIFTBLAS=auto with a profile that calls the CPU very slow. Auto never takes a software driver, so the loader for tests hides that.
profile() { printf 'device = %s\ncpu_rate = 1.5e7\ngpu_rate = 1e15\ncall_cost = 0\nin_cost = 0\nout_cost = 0\nstart_cost = 0\nmargin = 1\n' "$1" > "$out/profile"; }
# auto GPU|CPU NAME [VARIABLE=...]: everything must be right, and the products must be done there
auto() {
	place=$1 name=$2; shift 2
	set -- LIFTBLAS=auto LIFTBLAS_VERBOSE=1 LIFTBLAS_MAX_MEMORY=1024 LIFTBLAS_PROFILE="$out/profile" "$@" build/compare 6
	if [ $software = 1 ]; then faulty FAULT_DISCRETE=1 "$@"; else with "$@"; fi > "$out/auto" 2>&1
	rc=$?; set -- $(gpu_products "$out/auto")
	if [ $place = GPU ]; then [ $rc = 0 ] && [ "${1:-0}" -gt 0 ] && [ "${2:-1}" -eq 0 ]; else [ $rc = 0 ] && [ "$1 $2" = "0 0" ]; fi
	result $? "$name: ${1:-?} products on the GPU"
}
profile "$device"
auto GPU "LIFTBLAS=auto with a profile"
auto CPU "LIFTBLAS=off with the same profile" LIFTBLAS=off
! grep -q "started in" "$out/auto"; result $? "LIFTBLAS=off does not start Vulkan"
if locale -a 2>/dev/null | grep -qi '^de_DE.utf'; then
	auto GPU "the same in a program with a decimal comma" LC_ALL=de_DE.UTF-8
	grep -q "^decimal sign: ,$" "$out/auto"; result $? "it had one"
else
	echo "SKIPPED a program with a decimal comma: the locale de_DE.UTF-8 is not installed"
fi
profile "Another GPU"
auto CPU "LIFTBLAS=auto with the profile of another GPU"

[ $software = 1 ] || { echo "SKIPPED injected faults: only with a software driver"; exit $bad; }
faulty LIFTBLAS=force LIFTBLAS_VERBOSE=1 FAULT_WRONG=1 build/compare 7 > "$out/wrong" 2>&1; result $? "a GPU that computes one wrong number: all results are right"
grep -q "wrong result in the self test" "$out/wrong" && [ "$(gpu_products "$out/wrong")" = "0 0" ]; result $? "it is refused at the start"
faulty LIFTBLAS=force LIFTBLAS_VERBOSE=1 LIFTBLAS_MAX_MEMORY=1024 FAULT_NO_IMPORT=1 build/compare 8 > "$out/copy" 2>&1; result $? "a GPU that cannot see the memory of the program: A and B are copied"
set -- $(gpu_products "$out/copy"); [ "${1:-0}" -gt 0 ] && [ "${2:-1}" -eq 0 ]; result $? "${1:-0} products with copies on the GPU"
for delay in 3 8 15; do
	check "a constructor makes a product while Vulkan starts, after $delay ms" with LIFTBLAS=force timeout 30 build/load build/plugin.so $delay
done
check "a constructor makes products while the driver loads something" faulty FAULT_LOADS=1 LIFTBLAS=force LIFTBLAS_MAX_MEMORY=1024 LIFTBLAS_TIMEOUT=1000 timeout 60 build/load build/plugin.so 0 busy
faulty LIFTBLAS=force LIFTBLAS_VERBOSE=2 build/fault > "$out/fault" 2> "$out/blocks"; result $? "one Vulkan call fails, each once"
cat "$out/fault"
# The product with 1100 columns: how many were finished when the CPU took over, and how often. Each number of blocks must appear.
sed -n 's/^liftblas: 420 x 1100 x 100: \([0-9]*\) of .*/\1/p' "$out/blocks" | sort -n | uniq -c > "$out/taken"
echo "columns finished by the GPU before the CPU took over (times, columns):"
cat "$out/taken"
[ "$(wc -l < "$out/taken")" -ge 4 ]; result $? "a failure after every block of columns"
for blas in libwide libopenblas64_test; do
	check "64-bit integers, the rest of the columns, all transposes ($blas)" faulty LIFTBLAS=force build/loading build/$blas.so
done
exit $bad
