#!/bin/sh
# SPDX-License-Identifier: BSD-3-Clause
# run.sh LIBRARY [single|double]: all tests with this build of the library, for SGEMM, DGEMM or both. Without a usable Vulkan device only
# the way to the CPU is tested.
# SHORT=1: fewer tries of the slow tests, for DGEMM only. For small computers; before a release all of them must run.
# Injected faults, and forks and exits during a job, only run with a software driver: on a real GPU they may stop the computer.
[ "$(uname)" = Linux ] || { echo "Linux only. On macOS these tests are suspected of a kernel panic in the GPU driver." >&2; exit 1; }
cd "$(dirname "$0")/.." || exit 1
if [ -z "$2" ]; then
	both=0
	for p in single double; do echo "== $p precision"; tests/run.sh "$1" $p || both=1; done
	exit $both
fi
library=$PWD/$1 bad=0 precision=$2 programs=build/$2 inner=$(dirname "$1")
# small: a limit in MiB with which a product needs several blocks. DGEMM keeps many planes, and gives products with NaN and Inf to the CPU.
if [ $precision = double ]; then small=4 returned=60; else small=1 returned=0; fi
seconds=20
if [ $precision = double ] && [ "$SHORT" = 1 ]; then seconds=5; export TEST_SHARE=4; echo "SHORT=1: fewer tries"; fi
with() { env LD_PRELOAD="$library" "$@"; }
result() { if [ "$1" -eq 0 ]; then echo "ok      $2"; else echo "FAILED  $2"; bad=1; fi; }
# check NAME COMMAND...: prints the end of the output if it fails
check() { name=$1; shift; "$@" > "$out/last" 2>&1; rc=$?; result $rc "$name"; [ $rc = 0 ] || tail -8 "$out/last"; }
gpu_products() { sed -n 's/^liftblas: \([0-9]*\) products on the GPU, \([0-9]*\) came back.*/\1 \2/p' "$1"; }
out=$(mktemp -d) || exit 1
trap 'rm -rf "$out"' EXIT

with LIFTBLAS=force LIFTBLAS_VERBOSE=1 $programs/compare > "$out/gpu" 2>&1
result $? "all options and random shapes, LIFTBLAS=force"
cat "$out/gpu"
device=$(sed -n 's/^liftblas: \(.*\), started in .*/\1/p' "$out/gpu")
[ $precision = double ] && grep -q "DGEMM stays on the CPU" "$out/gpu" && device=
if [ -n "$device" ]; then
	set -- $(gpu_products "$out/gpu")
	[ "${1:-0}" -gt 0 ] && [ "${2:-99}" -le $returned ]; result $? "the GPU did all of them, at most $returned came back"
else
	echo "NO GPU: the tests below only show the way to the CPU"
	[ "$NEED_GPU" != 1 ]; result $? "a GPU is there, or is not asked for"
fi

check "the same with $small MiB of GPU memory" with LIFTBLAS=force LIFTBLAS_MAX_MEMORY=$small $programs/compare 2
check "the same with LIFTBLAS=off" with LIFTBLAS=off $programs/compare 3
check "the same with LIFTBLAS=auto" with LIFTBLAS=auto LIFTBLAS_PROFILE=/nonexistent $programs/compare 4
check "the same without a Vulkan driver" with LIFTBLAS=force VK_DRIVER_FILES=/nonexistent $programs/compare 5

$programs/errors > "$out/errors.cpu" 2>&1
with LIFTBLAS=force $programs/errors > "$out/errors.gpu" 2>&1
check "wrong arguments: same messages and results as the CPU library" cmp "$out/errors.cpu" "$out/errors.gpu"

# Only subnormal numbers, the sign of zero and other rounding modes may differ (see the README), and for DGEMM nothing. What
# "differs" means where CPU libraries do not agree either: see numbers.c.
cpu=$(ldd $programs/numbers | awk '/blas/ {print $3; exit}')
with LIFTBLAS=force $programs/numbers "$cpu" ${device:+gpu} > "$out/numbers"; result $? "special numbers"
cat "$out/numbers"
if [ $precision = double ]; then allowed=nothing; else allowed="subnormal|minus zero|rounding"; fi
! grep differs "$out/numbers" | grep -vE "$allowed"; result $? "differences: $allowed"

with LIFTBLAS=force OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $programs/process > "$out/process" 2>&1; result $? "threads, fork and exit"
cat "$out/process"

[ -n "$device" ] || exit $bad
# traps NAME VARIABLE=...: with traps a mistake ends the program, which must not happen while a real GPU works. So the flags come first.
traps() {
	name=$1; shift
	with "$@" $programs/traps "$cpu" flags > "$out/traps" 2>&1 && with "$@" $programs/traps "$cpu" on >> "$out/traps" 2>&1; result $? "$name"
	grep -E "WRONG|SKIPPED" "$out/traps"
}
# With 512 bits lavapipe has 16 lanes and matrices of 16 x 16, which DGEMM cannot use. Other drivers do not know this variable.
check "a GPU with other lanes" with LP_NATIVE_VECTOR_WIDTH=512 LIFTBLAS=force $programs/compare 10
traps "floating-point exceptions: only those of the result" LIFTBLAS=force
for way in jump flush; do
	with LIFTBLAS=force LIFTBLAS_VERBOSE=1 $programs/traps "$cpu" $way > "$out/way" 2>&1; result $? "a program that $([ $way = jump ] && echo "jumps out of a trap" || echo "flushes subnormal numbers to zero")"
	grep -E "WRONG|SKIPPED|self test" "$out/way"
	grep -qE "SKIPPED|, 0 came back to the CPU" "$out/way"; result $? "the GPU did all of its products"
done
traps "the same traps with $small MiB of GPU memory" LIFTBLAS=force LIFTBLAS_MAX_MEMORY=$small
traps "the same with LIFTBLAS=auto" LIFTBLAS=auto LIFTBLAS_PROFILE=/nonexistent LIFTBLAS_MIN_SIZE=0.1
if [ $precision = double ]; then
	for way in "1 1024" "3 1024" "8 1024" "1 12" "8 12"; do # threads of the CPU, MiB of GPU memory
		with LIFTBLAS=force OPENBLAS_NUM_THREADS=${way% *} OMP_NUM_THREADS=${way% *} LIFTBLAS_MAX_MEMORY=${way#* } $programs/compare 9
	done | grep "^bits" | sort | uniq -c > "$out/bits"
	cat "$out/bits"
	[ "$(wc -l < "$out/bits")" -eq 1 ] && grep -q "^ *5 " "$out/bits"; result $? "the same bits with 1, 3 and 8 threads and in any number of blocks"
	check "every step of DGEMM on the GPU, bit for bit" env LIFTBLAS=force $inner/steps $seconds
	check "the same with 8 MiB, in several blocks" env LIFTBLAS=force LIFTBLAS_MAX_MEMORY=8 $inner/steps $seconds 2
	if command -v python3 > /dev/null; then
		check "difficult inputs: the accuracy rule against exact fractions" env LIFTBLAS=force python3 tests/oracle.py $inner/steps
	else
		echo "SKIPPED difficult inputs: they need Python"
	fi
fi
check "every name of GEMM, with integers of 32 and 64 bits" with LIFTBLAS=force $programs/names $programs/stub.so
check "loaded by a thread: only the main thread starts Vulkan" env LIFTBLAS=force $programs/worker "$library"
software=1; grep -q SKIPPED "$out/process" && software=0
faulty() { with LIFTBLAS_MAX_MEMORY=$small LD_LIBRARY_PATH="$PWD/build/fault_loader${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" REAL_VULKAN="$real" "$@"; }
real=${REAL_VULKAN:-$(ldconfig -p | sed -n 's/.*libvulkan.so.1 .*=> //p' | head -1)}

# LIFTBLAS=auto with a profile that calls the CPU very slow. Auto never takes a software driver, so the loader for tests hides that.
# profile DEVICE [flop/s of the CPU]
profile() {
	printf 'device = %s\nstart_cost = 0\n' "$1" > "$out/profile"
	for p in "" double_; do printf "${p}%s\n" "cpu_rate = ${2:-1.5e7}" "gpu_rate = 1e15" "call_cost = 0" "in_cost = 0" "out_cost = 0" "margin = 1"; done >> "$out/profile"
}
# auto GPU|CPU NAME [VARIABLE=...]: everything must be right, and the products must be done there
auto() {
	place=$1 name=$2; shift 2
	set -- LIFTBLAS=auto LIFTBLAS_VERBOSE=1 LIFTBLAS_MAX_MEMORY=1024 LIFTBLAS_PROFILE="$out/profile" "$@" $programs/compare 6
	if [ $software = 1 ]; then faulty FAULT_DISCRETE=1 "$@"; else with "$@"; fi > "$out/auto" 2>&1
	rc=$?; set -- $(gpu_products "$out/auto")
	if [ $place = GPU ]; then [ $rc = 0 ] && [ "${1:-0}" -gt 0 ] && [ "${2:-99}" -le $returned ]; else [ $rc = 0 ] && [ "$1 $2" = "0 0" ]; fi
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
# wide CODE NAME: a product that needs 26 planes
wide() {
	code=$1 name=$2; set -- LIFTBLAS=auto LIFTBLAS_MAX_MEMORY=1024 LIFTBLAS_PROFILE="$out/profile" $inner/steps wide
	if [ $software = 1 ]; then faulty FAULT_DISCRETE=1 "$@"; else env "$@"; fi > "$out/wide" 2>&1
	[ $? = $code ]; result $? "$name: $(tail -1 "$out/wide")"
}
if [ $precision = double ]; then
	wide 0 "a product that needs many planes, if the profile says that they pay"
	profile "$device" 9.99e14
	wide 3 "the same, if only 16 planes pay"
fi
profile "Another GPU"
auto CPU "LIFTBLAS=auto with the profile of another GPU"

[ $software = 1 ] || { echo "SKIPPED injected faults: only with a software driver"; exit $bad; }
faulty LIFTBLAS=force LIFTBLAS_VERBOSE=1 FAULT_WRONG=1 $programs/compare 7 > "$out/wrong" 2>&1; result $? "a GPU that computes one wrong number: all results are right"
grep -q "wrong result in the self test" "$out/wrong" && [ "$(gpu_products "$out/wrong")" = "0 0" ]; result $? "it is refused at the start"
if [ $precision = double ]; then
	faulty LIFTBLAS=force LIFTBLAS_VERBOSE=1 FAULT_WRONG=2 $programs/compare 7 > "$out/wrong" 2>&1; result $? "a GPU that computes only DGEMM wrong: all results are right"
	set -- $(gpu_products "$out/wrong"); grep -q "wrong result in the self test for FP64" "$out/wrong" && [ "$1" = 0 ]; result $? "DGEMM stays on the CPU"
	# The shader that splits numbers of more than 96 bits, which only the product with 26 planes uses, loses the highest ones.
	faulty LIFTBLAS=force LIFTBLAS_VERBOSE=1 LIFTBLAS_MAX_MEMORY=1024 FAULT_CONSTANT="6 7 6" $inner/steps wide > "$out/wrong" 2>&1
	[ $? = 3 ] && grep -q "with 26 planes, DGEMM stays" "$out/wrong" && grep -q "and 0 of an ordinary product" "$out/wrong"
	result $? "a GPU that translates one shader wrong: DGEMM stays on the CPU from then on"
fi
faulty LIFTBLAS=force LIFTBLAS_VERBOSE=1 LIFTBLAS_MAX_MEMORY=1024 FAULT_NO_IMPORT=1 $programs/compare 8 > "$out/copy" 2>&1; result $? "a GPU that cannot see the memory of the program: A and B are copied"
set -- $(gpu_products "$out/copy"); [ "${1:-0}" -gt 0 ] && [ "${2:-99}" -le $returned ]; result $? "${1:-0} products with copies on the GPU"
for delay in 3 8 15; do
	check "a constructor makes a product while Vulkan starts, after $delay ms" with LIFTBLAS=force timeout 30 $programs/load $programs/plugin.so $delay
done
check "a constructor makes products while the driver loads something" faulty FAULT_LOADS=1 LIFTBLAS=force LIFTBLAS_MAX_MEMORY=1024 LIFTBLAS_TIMEOUT=1000 timeout 60 $programs/load $programs/plugin.so 0 busy
faulty LIFTBLAS=force LIFTBLAS_VERBOSE=2 $programs/fault > "$out/fault" 2> "$out/blocks"; result $? "one Vulkan call fails, each once"
cat "$out/fault"
# The product with 1100 columns: how many were finished when the CPU took over, and how often. Each number of blocks must appear.
sed -n 's/^liftblas: 420 x 1100 x 100: \([0-9]*\) of .*/\1/p' "$out/blocks" | sort -n | uniq -c > "$out/taken"
echo "columns finished by the GPU before the CPU took over (times, columns):"
cat "$out/taken"
[ "$(wc -l < "$out/taken")" -ge 4 ]; result $? "a failure after every block of columns"
for blas in libwide libopenblas64_test; do
	check "64-bit integers, the rest of the columns, all transposes ($blas)" faulty LIFTBLAS=force $programs/loading $programs/$blas.so
done
exit $bad
