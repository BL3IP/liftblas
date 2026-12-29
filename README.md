# LiftBLAS

LiftBLAS runs the large matrix products of a Linux program, SGEMM and DGEMM, on the GPU, through Vulkan cooperative matrices. The GPU needs no FP64: DGEMM is computed with exact 8-bit integers, see "How DGEMM works". The program is not changed and not recompiled. All other calls go to the CPU BLAS as before, and so does every product that the GPU is not expected to do faster.

It was made for the Apple M5 Max under Linux, where the GPU has matrix units that OpenBLAS does not use.

## Results

One computer: Apple MacBook Pro (14-inch, M5 Max, 2026), kernel 7.4.0-m5dev-scaler, Vulkan driver from mesa-aurora 27.0.0, FP32 only. Fans under kernel control and already near 7800 rpm. Whole calls with everything included, median of 9 turns, CPU and GPU alternating:

| Product | Fedora's OpenBLAS 0.3.34, ms | patched OpenBLAS, ms | GPU, ms | faster than Fedora's | faster than patched |
|---|---|---|---|---|---|
| 1536 x 1536 | 5.2 | 2.8 | 1.4 to 1.5 | 3.4 times | 2.1 times |
| 2048 x 2048 | 12.3 | 6.6 | 2.3 to 2.7 | 4.6 times | 2.8 times |
| 4096 x 4096 | 97.2 | 51.8 | 11.9 to 12.2 | 8.0 times | 4.3 times |
| 8192 x 8192 | 854.2 | 400.5 | 82.7 to 83.0 | 10.3 times | 4.8 times |

**Fedora's OpenBLAS is what people have. The patched one is the fairer measure of the GPU**: it uses the CPU of the M5 better, but its patches are not in a release. The highest rate was 13.3 TFLOPS, at 8192.

With the built-in numbers the GPU gets square products from 1536 on, and flat ones such as 4096 x 4096 x 256. Among the measured shapes, 1024 and below stay on the CPU. Every measured shape that goes to the GPU was at least 1.1 times faster there, against both libraries. Small sizes vary: at 1024 the GPU reached between 2.6 and 4.6 TFLOPS in three runs.

The same in a NumPy program (`a @ b`, Fedora's BLAS, one run each):

| Products | without LiftBLAS | with LiftBLAS |
|---|---|---|
| 200 of 1024 x 1024 | 0.736 s | 0.801 s, all on the CPU, see "Cost" below |
| 60 of 2048 x 2048 | 1.344 s | 0.769 s, the first ones on the CPU, until the start of Vulkan pays |
| 20 of 4096 x 4096 | 2.939 s | 0.251 s |
| 6 of 8192 x 8192 | 7.429 s | 0.512 s |

<details><summary>All shapes against Fedora's OpenBLAS</summary>

model: Apple MacBook Pro (14-inch, M5 Max, 2026)  
kernel: 7.4.0-m5dev-scaler  
driver: mesa-aurora-vulkan-drivers-27.0.0-13.fc45.aurora.aarch64  
CPU library: openblas-openmp-0.3.34-1.fc45.aarch64, sha256 60bf5e9c5c9dfc98  
LiftBLAS: 4e751d7  

| m x n x k | CPU, ms | GPU, ms | CPU, TFLOPS | GPU, TFLOPS | GPU is faster by | default |
|---|---|---|---|---|---|---|
| 256 x 256 x 256 | 0.06 | 0.24 | 0.53 | 0.14 | 0.26 | CPU |
| 512 x 512 x 512 | 0.28 | 0.19 | 0.94 | 1.42 | 1.51 | CPU |
| 768 x 768 x 768 | 0.70 | 0.31 | 1.29 | 2.95 | 2.28 | CPU |
| 1024 x 1024 x 1024 | 1.82 | 0.82 | 1.18 | 2.63 | 2.23 | CPU |
| 1536 x 1536 x 1536 | 5.21 | 1.52 | 1.39 | 4.78 | 3.44 | GPU |
| 2048 x 2048 x 2048 | 12.26 | 2.69 | 1.40 | 6.39 | 4.56 | GPU |
| 3000 x 3000 x 3000 | 38.85 | 5.65 | 1.39 | 9.56 | 6.88 | GPU |
| 4096 x 4096 x 4096 | 97.25 | 12.21 | 1.41 | 11.26 | 7.97 | GPU |
| 6000 x 6000 x 6000 | 298.22 | 34.48 | 1.45 | 12.53 | 8.65 | GPU |
| 8192 x 8192 x 8192 | 854.18 | 83.01 | 1.29 | 13.24 | 10.29 | GPU |
| 4096 x 4096 x 128 | 9.21 | 1.95 | 0.47 | 2.21 | 4.73 | CPU |
| 4096 x 4096 x 256 | 17.30 | 2.38 | 0.50 | 3.61 | 7.27 | GPU |
| 4096 x 4096 x 512 | 29.79 | 3.04 | 0.58 | 5.65 | 9.80 | GPU |
| 8192 x 8192 x 256 | 54.58 | 5.88 | 0.63 | 5.84 | 9.28 | GPU |
| 4096 x 128 x 4096 | 9.18 | 1.81 | 0.47 | 2.37 | 5.06 | CPU |
| 4096 x 256 x 4096 | 78.50 | 3.10 | 0.11 | 2.77 | 25.33 | GPU |
| 4096 x 512 x 4096 | 37.44 | 2.99 | 0.46 | 5.74 | 12.51 | GPU |
| 128 x 4096 x 4096 | 8.91 | 1.89 | 0.48 | 2.28 | 4.72 | CPU |
| 256 x 4096 x 4096 | 15.02 | 1.99 | 0.57 | 4.31 | 7.54 | GPU |
| 512 x 4096 x 4096 | 32.42 | 2.98 | 0.53 | 5.77 | 10.88 | GPU |
| 16384 x 512 x 512 | 15.04 | 2.08 | 0.57 | 4.13 | 7.24 | GPU |
| 512 x 512 x 16384 | 18.04 | 3.29 | 0.48 | 2.61 | 5.48 | GPU |

The CPU time of 4096 x 256 x 4096 is far off its neighbours. Do not take the factor of that line for a gain of the GPU.

</details>

<details><summary>All shapes against the patched OpenBLAS</summary>

model: Apple MacBook Pro (14-inch, M5 Max, 2026)  
kernel: 7.4.0-m5dev-scaler  
driver: mesa-aurora-vulkan-drivers-27.0.0-13.fc45.aurora.aarch64  
CPU library: OpenBLAS 0.3.34 with patches that are not in a release, sha256 ee2a88d7d078e16e  
LiftBLAS: 4e751d7  

| m x n x k | CPU, ms | GPU, ms | CPU, TFLOPS | GPU, TFLOPS | GPU is faster by | default |
|---|---|---|---|---|---|---|
| 256 x 256 x 256 | 0.02 | 0.23 | 1.48 | 0.14 | 0.10 | CPU |
| 512 x 512 x 512 | 0.13 | 0.18 | 2.11 | 1.50 | 0.71 | CPU |
| 768 x 768 x 768 | 0.34 | 0.32 | 2.69 | 2.86 | 1.06 | CPU |
| 1024 x 1024 x 1024 | 0.78 | 0.47 | 2.75 | 4.60 | 1.67 | CPU |
| 1536 x 1536 x 1536 | 2.81 | 1.35 | 2.58 | 5.37 | 2.08 | GPU |
| 2048 x 2048 x 2048 | 6.60 | 2.33 | 2.60 | 7.38 | 2.84 | GPU |
| 3000 x 3000 x 3000 | 21.13 | 5.53 | 2.56 | 9.77 | 3.82 | GPU |
| 4096 x 4096 x 4096 | 51.82 | 11.90 | 2.65 | 11.55 | 4.35 | GPU |
| 6000 x 6000 x 6000 | 163.42 | 34.06 | 2.64 | 12.68 | 4.80 | GPU |
| 8192 x 8192 x 8192 | 400.45 | 82.75 | 2.75 | 13.29 | 4.84 | GPU |
| 4096 x 4096 x 128 | 1.69 | 1.54 | 2.54 | 2.79 | 1.10 | CPU |
| 4096 x 4096 x 256 | 3.19 | 1.87 | 2.69 | 4.59 | 1.70 | GPU |
| 4096 x 4096 x 512 | 6.02 | 2.51 | 2.85 | 6.83 | 2.39 | GPU |
| 8192 x 8192 x 256 | 12.49 | 5.40 | 2.75 | 6.36 | 2.31 | GPU |
| 4096 x 128 x 4096 | 1.85 | 1.35 | 2.33 | 3.18 | 1.37 | CPU |
| 4096 x 256 x 4096 | 3.39 | 1.62 | 2.54 | 5.30 | 2.09 | GPU |
| 4096 x 512 x 4096 | 6.52 | 2.42 | 2.63 | 7.10 | 2.70 | GPU |
| 128 x 4096 x 4096 | 1.91 | 1.38 | 2.25 | 3.12 | 1.39 | CPU |
| 256 x 4096 x 4096 | 3.40 | 1.73 | 2.53 | 4.97 | 1.96 | GPU |
| 512 x 4096 x 4096 | 6.63 | 2.50 | 2.59 | 6.88 | 2.65 | GPU |
| 16384 x 512 x 512 | 3.36 | 1.62 | 2.56 | 5.29 | 2.07 | GPU |
| 512 x 512 x 16384 | 4.54 | 2.21 | 1.89 | 3.88 | 2.05 | GPU |

</details>

The raw files are in `results/`, made by `tools/measure.sh`, `tools/numpy_time.py` and `tools/numpy_turns.sh`. `tools/table.sh` turns them into the long tables. They were measured with commit 4e751d7. Later changes concern the start in programs with several threads, and tests. One of them is in the way of every product on the GPU: the lock is now taken with a time limit; its effect on speed was not measured.

## Use

```
make && sudo make install                 # or build the RPM, see below
liftblas-calibrate                        # once: measures this computer and the BLAS that your programs use
liftblas python3 my_program.py            # this program uses the GPU
LIFTBLAS_VERBOSE=1 liftblas python3 my_program.py   # and says how many products went there
```

**Calibrate with the BLAS library that your programs use.** Without an option, `liftblas-calibrate` takes the first of FlexiBLAS, OpenBLAS and libblas that it finds. `liftblas-calibrate -l /path/to/library.so` takes another one. A slower CPU library gives more products to the GPU. If you change the library, calibrate again. For the M5 Max there are built-in numbers. They come from a patched OpenBLAS 0.3.34 that is not in a release, the fastest CPU library that was measured. So with another library, Fedora's own OpenBLAS for example, they leave products on the CPU that the GPU would win, until `liftblas-calibrate` fits them to yours.

To build it you need a C compiler, make, glslang and the Vulkan headers. The tests also need the development package of a BLAS (`openblas-devel` on Fedora, `libopenblas-dev` on Debian and Ubuntu). You need a Vulkan 1.3 driver with FP32 cooperative matrices to win anything. Without one, everything stays on the CPU. DGEMM also needs matrices of 8-bit integers without a sign and with 32-bit sums, 8 x 8 x 8 or 16 x 16 x 16.

Installing changes nothing for programs that are started without `liftblas`. `sudo make uninstall` removes the three installed files, and `rm -r ~/.cache/liftblas` the profile.

**Fedora package:** put a source archive into `~/rpmbuild/SOURCES` and run `rpmbuild -bb packaging/liftblas.spec`. The CI file shows the exact commands.

| Variable | Meaning |
|---|---|
| `LIFTBLAS` | `auto` (default), `off`, or `force`: every valid product goes to the GPU, for tests |
| `LIFTBLAS_VERBOSE` | `1`: a summary at the end and the reason if the GPU is not used. `2`: also one line per product. Default: silent |
| `LIFTBLAS_MIN_SIZE` | products with a cube root of m n k below this stay on the CPU |
| `LIFTBLAS_MAX_MEMORY` | GPU memory that this library may own, in MiB, default 1024, copies of A and B included. A and B that the GPU reads in place do not count. It keeps the working memory until the program ends |
| `LIFTBLAS_TIMEOUT` | longest wait in ms for one job, and for the product of another thread, default 10000 |
| `LIFTBLAS_PROFILE` | another place for the profile |

`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and the CPU affinity also limit the threads of LiftBLAS (8 at most).

## Who gets a product

The time on both sides is estimated from m, n and k: the CPU by its best rate, the GPU by a cost per call, per byte of A and B, per byte of C, and per operation. `liftblas-calibrate` measures these numbers. It then raises a safety margin until every measured shape that goes to the GPU is at least 1.1 times faster there, with the median of 9 alternating runs and everything included. A GPU that was never measured gets nothing: Vulkan is started once to look at its name, and then not used.

Starting Vulkan takes longer than many products. So the first products stay on the CPU, until the time that the GPU would have saved is as long as the start.

## How it works

1. A and B are made visible to the GPU without a copy, if the driver allows it. If not, for example for a file that is mapped read-only, they are copied.
2. One shader packs op(A) and op(B) into panels in GPU memory. It covers all transposes, both storage orders and all leading dimensions.
3. A second shader multiplies the panels with the matrix units. Work is submitted in pieces of about 10 ms, because the desktop uses the same GPU. On the M5 Max, 3 of 663 pieces took 11 to 16 ms by the GPU's own clock, all others 11 ms or less. That came from a test build whose output is not in `results/`. In the runs of the tables the CPU timed the longest piece at 12.6 to 23.9 ms.
4. The result lands in memory of LiftBLAS. When all of it is there, CPU threads compute C = beta C + alpha T.

**The GPU never writes into memory of the program.** After any failure (no memory, lost device, timeout) C is unchanged and the CPU does the product. If the result does not fit into the memory limit, C is written in blocks of whole columns, each one after its part is complete. The CPU then does only the columns that are left.

## How DGEMM works

The GPU has no FP64, but its matrix units multiply 8-bit integers without any error. So DGEMM takes another way than SGEMM:

1. One shader looks at every number of A and B and notes for each row of A and each column of B: the norm, the largest and the smallest exponent, and how many numbers are how large.
2. The CPU finds from these facts a power of two for each row and column, and the smallest number of moduli for which the promise below holds. This choice depends only on A and B and their shape. If there is none, the CPU library does the product. Nothing is written into C before this decision.
3. A and B are scaled and rounded to integers. For each modulus (256, 253, 251 ...), the GPU multiplies the remainders, which fit into 8 bits. Ordinary random numbers need about 15 to 17 of these products.
4. The Chinese remainder theorem gives the exact product of the integers back. It is rounded once, to nearest, also if the result is subnormal.

**The promise:** no entry of A B is further from the exact result than 2.000001 x 2^-53 times the same entry of |A| |B|, plus half of the smallest subnormal number if the result is subnormal. That does not depend on k. The usual bound for a CPU library is about k x 2^-53 times |A| |B|. After that comes C = beta C + alpha A B on the CPU, with its usual roundings.

Products that go to the CPU for other reasons than their size: NaN or infinity in A or B, a result that may overflow, rows or columns with only subnormal numbers, k above 66051, an alpha that is not finite, a rounding mode other than to nearest, and numbers of very different size where the promise would need more than 28 moduli.

The idea to build an exact product from small integers is that of the Ozaki scheme. [Schwarz and others](https://arxiv.org/abs/2511.13778) and [Brower and others](https://arxiv.org/abs/2611.19008) show how to keep a promise for each entry with it. LiftBLAS uses remainders instead of slices.

## What programs can use it

| Program calls | Works |
|---|---|
| `sgemm_`, `cblas_sgemm`, `dgemm_`, `cblas_dgemm` from FlexiBLAS, OpenBLAS or another library | yes |
| the same names with 64-bit integers from `libflexiblas64`, `libopenblas64` and their variants on Fedora | yes, recognised by the file name. In another library of this kind, sizes beyond 2^31 are misread |
| `sgemm_64_`, `cblas_sgemm64_`, `dgemm_64_`, `cblas_dgemm64_` (OpenBLAS with a suffix) | yes |
| `scipy_...` names of the OpenBLAS inside NumPy and SciPy wheels | yes |
| BLAS linked statically into the program, or found with `dlsym` (Julia, `ctypes`) | no |
| products that a BLAS library starts inside itself, such as LAPACK in OpenBLAS | no |
| `ssyrk` and `dsyrk`, which NumPy uses for `a @ a.T`, `sgemmt`, `strsm` and all others | no, CPU |
| FP16, complex numbers | no, CPU |

No FlexiBLAS hook is needed: programs reach FlexiBLAS through the same names.

## What is different from a CPU BLAS

- **Rounding.** The last digits differ, as they do between two CPU libraries. For DGEMM see the promise above. For SGEMM the tests allow an error of (k + 4) times the FP32 precision, relative to the sum of |a b|. On the M5 Max the largest error in six square products up to 257 was 2.1e-7 in the same measure.
- **Repeatability.** The same call with the same settings gives the same bits, if the GPU does the product both times. For DGEMM the memory limit and the number of CPU threads do not matter either. But the CPU library has other last digits, and a product can go there: the first large products of a program do, and so does one after a fault, or one that does not fit into the memory limit. So two equal products in one program can differ in the last digits.
- **Rounding mode.** The GPU always rounds to nearest. DGEMM goes to the CPU library if the program has set another mode with `fesetround()`. SGEMM does not look at the mode.
- **Subnormal numbers.** DGEMM keeps them. In SGEMM the M5 GPU treats numbers in A and B below 1.18e-38 as 0, and so it does with results of the product below that. OpenBLAS keeps them. Example: 1e-40 times 1e10 is 1e-30 on the CPU and 0 on the GPU. So the error of one product is below 1.18e-38 times the other factor, which matters only if that factor is huge. Subnormal numbers in C stay with beta = 1. A result of 0 in SGEMM can have the other sign (-0 instead of 0) if alpha is negative.
- **NaN, Inf, overflow.** The tests find them in the same places as with OpenBLAS. alpha is applied to the finished sum, so a sum that overflows stays Inf even if alpha is small. OpenBLAS did the same in the test.
- **Cost for products that stay on the CPU.** No difference was found: 200 NumPy products of 1024 x 1024 took 0.520 s without LiftBLAS, 0.525 s with it switched off, and 0.514 s with it (medians of 9 alternating turns, single turns between 0.50 and 0.64 s). An earlier series, not in `results/`, gave 0.420, 0.429 and 0.432 s. So a cost of up to about 3 % cannot be ruled out.
- **Power.** Not measured.
- **Overlap.** BLAS forbids that C overlaps A or B. A program that does it anyway gets a wrong result from every library, and possibly a different wrong one from this library, above all when the CPU takes over in the middle.
- **Threads.** Products of several threads run on the GPU one after the other. A thread waits for its turn, even if the CPU would have been faster than waiting. After `LIFTBLAS_TIMEOUT` it takes the CPU.
- **Names.** The library exports 16 names of BLAS functions. A program that looks for one of them with `dlsym(RTLD_DEFAULT, ...)` finds it, even if no BLAS has it. Calling it then ends the program with a message.
- **fork().** A child of a process that has already used the GPU stays on the CPU. **It must end with `_exit()` or `exec()`**, as the children of Python's `multiprocessing` do. A normal `exit()` can hang in the Vulkan driver, which waits for threads that only the parent has. `LIFTBLAS=off`, or a fork before the first large product, avoids this. A child that is made before that can use the GPU.
- **Only the main thread starts Vulkan.** Products of other threads stay on the CPU until the main thread has started it with a product of its own. So a program that calls BLAS only from other threads, a thread pool for example, does not use the GPU at all. To change that, let the main thread make large products until `LIFTBLAS_VERBOSE=1` reports the start. One is usually not enough: the start has to pay, see "Who gets a product". With the built-in numbers for the M5 Max a single product does that only from about 5400 x 5400 x 5400. The savings of smaller ones add up, those of other threads included. The reason: if `main()` returned while another thread is starting Vulkan, the driver would crash the program. What is left is a program where another thread calls `exit()` during the start in the main thread, some 20 to 100 ms once per program.
- **Products in the constructor of a library.** They are right, but they can be slow. In the main thread, the first one can wait for a driver that needs the lock of the dynamic loader: with lavapipe the start gave up after 10 s (`LIFTBLAS_TIMEOUT`), and the CPU did the product. In another thread, each product can wait as long for its turn.
- **Do not kill a program while a product runs, on an Apple M5 with a current Aurora kernel.** A GPU program that is killed, with Ctrl-C too, can stop the GPU until the next restart. This is a limit of the kernel and concerns every GPU program, see [linux#8957](https://github.com/aurora-silicon/linux/issues/8957). A fix is tested, but not merged. Let a running product finish first.

## Tests

`make check` works on any Linux computer. `make check-gpu` needs the matrix units and fails if a product comes back to the CPU. The tests compare with the product in double precision over all options and random shapes, with NaN and Inf, and check that nothing outside C is written. They also cover threads, `fork()`, cancelled threads, products in the constructor of a library, calls while the program ends, and programs with a decimal comma.

DGEMM has tests of its own: every step on the GPU against a model with integers, bit for bit; the accuracy rule on 594 difficult inputs against exact fractions; and the same bits with any number of threads and blocks. `tests/oracle.py` prints a checksum of all its results. With the seeds 1, 2 and 3 the M5 Max and lavapipe gave the same three.

With a software driver such as lavapipe, 20 Vulkan functions fail on purpose, each one once at every place where it is called. `vkGetFenceStatus` and the query of the matrix shapes are not among them. **These injected faults, and forks and exits during a job, never run on a real GPU.** They abandon running jobs, which can stop the GPU (see above), and under macOS they are suspected of a kernel panic in the GPU driver. For the same reason the source does not compile for macOS.

On the M5 Max these tests ran on the matrix units: all options and random shapes, wrong arguments, special numbers, eight threads, a fork before the first product, a normal end of the program, a library loaded by a thread, `LIFTBLAS=auto`, and NumPy. The injected faults, the risky process cases, and programs with 64-bit integers ran only with lavapipe.

No test covers the message when a BLAS function is called that no loaded library has, the check that imported memory is coherent, and the rule that programs with raised rights ignore the variables and paths. The list of what is not tested at all follows below.

Lavapipe, the software driver of Mesa, has cooperative matrices since Mesa 26.2, but not for FP32. So the CI uses a test build that replaces the matrix instruction by ordinary shader code. It also makes fewer tries of the slow DGEMM tests (`SHORT=1`), because it has small computers. The instruction itself is tested only on real hardware.

## Not tested

- Any GPU with matrix units other than the M5 Max. The CI has none.
- Injected faults, a lost device, a timeout, and forks and exits during a job on a real GPU: only on a software driver, see above.
- A GPU that computes wrong only now and then. The self test at the start finds a broken driver, not a rare error later.
- Two programs that use the GPU for large products at the same time, and long runs of hours.
- Sleep and wake-up of the computer during a product.
- Sizes beyond 2^31 with 64-bit integers. LiftBLAS recognises libraries with 64-bit integers under the plain names only by their file name. With one that it does not know, such a product could be wrong.
- Programs with 64-bit integers on a real GPU, AMD drivers, x86 with a real GPU, big-endian computers (it does not compile there).
- PyTorch and other large programs. NumPy is tested.
- NVIDIA cards. The driver 620.85.02 lists no FP32 matrix shape for an RTX 5080 Laptop GPU, so LiftBLAS should leave everything on the CPU there. For NVIDIA cards the CUDA Toolkit has [NVBLAS](https://docs.nvidia.com/cuda/nvblas/index.html), which redirects SGEMM and other BLAS calls to the GPU in a similar way, but only under their Fortran names (`sgemm_`, `sgemm`), not `cblas_sgemm`.
- A missing barrier between the two shaders. When it is taken out, lavapipe still gives the right result, so no test shows that it is needed or that it works.

## Licence

BSD-3-Clause. The panels follow the well-known way of [GotoBLAS](https://dl.acm.org/doi/10.1145/1356052.1356053). No code was taken from other projects.
