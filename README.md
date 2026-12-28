# LiftBLAS

LiftBLAS runs the large FP32 matrix products (SGEMM) of a Linux program on the GPU, through Vulkan cooperative matrices. The program is not changed and not recompiled. All other calls go to the CPU BLAS as before, and so does every product that the GPU cannot do faster.

It was made for the Apple M5 Max under Linux, where the GPU has matrix units that no BLAS library used.

@RESULTS@

## Use

```
make && sudo make install                 # or build the RPM, see below
liftblas-calibrate                        # once: measures this computer and the BLAS that your programs use
liftblas python3 my_program.py            # this program uses the GPU
LIFTBLAS_VERBOSE=1 liftblas python3 my_program.py   # and says how many products went there
```

**Calibrate with the BLAS library that your programs use.** Without an option, `liftblas-calibrate` takes the first of FlexiBLAS, OpenBLAS and libblas that it finds. `liftblas-calibrate -l /path/to/library.so` takes another one. A slower CPU library gives more products to the GPU. If you change the library, calibrate again. For the M5 Max there are built-in numbers. They come from a patched OpenBLAS 0.3.34 that is not in a release, the fastest CPU library that was measured. So with another library, Fedora's own OpenBLAS for example, they leave products on the CPU that the GPU would win, until `liftblas-calibrate` fits them to yours.

You need a C compiler, make, glslang and the Vulkan headers to build, and a Vulkan 1.3 driver with FP32 cooperative matrices to win anything. Without one, everything stays on the CPU.

Installing changes nothing for programs that are started without `liftblas`. `sudo make uninstall` removes the three installed files, and `rm -r ~/.cache/liftblas` the profile.

**Fedora package:** put a source archive into `~/rpmbuild/SOURCES` and run `rpmbuild -bb packaging/liftblas.spec`. The CI file shows the exact commands.

| Variable | Meaning |
|---|---|
| `LIFTBLAS` | `auto` (default), `off`, or `force`: every valid product goes to the GPU, for tests |
| `LIFTBLAS_VERBOSE` | `1`: a summary at the end and the reason if the GPU is not used. `2`: also one line per product. Default: silent |
| `LIFTBLAS_MIN_SIZE` | products with a cube root of m n k below this stay on the CPU |
| `LIFTBLAS_MAX_MEMORY` | GPU memory that this library may own, in MiB, default 1024, copies of A and B included. A and B that the GPU reads in place do not count. It keeps the working memory until the program ends |
| `LIFTBLAS_TIMEOUT` | longest wait for one job in ms, default 10000 |
| `LIFTBLAS_PROFILE` | another place for the profile |

`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and the CPU affinity also limit the threads of LiftBLAS (8 at most).

## Who gets a product

The time on both sides is estimated from m, n and k: the CPU by its best rate, the GPU by a cost per call, per byte of A and B, per byte of C, and per operation. `liftblas-calibrate` measures these numbers. It then raises a safety margin until every measured shape that goes to the GPU is at least 1.1 times faster there, with the median of 9 alternating runs and everything included. A GPU that was never measured gets nothing: Vulkan is started once to look at its name, and then not used.

Starting Vulkan takes longer than many products. So the first products stay on the CPU, until the time that the GPU would have saved is as long as the start.

## How it works

1. A and B are made visible to the GPU without a copy, if the driver allows it. If not, for example for a file that is mapped read-only, they are copied.
2. One shader packs op(A) and op(B) into panels in GPU memory. It covers all transposes, both storage orders and all leading dimensions.
3. A second shader multiplies the panels with the matrix units. Work is submitted in pieces of about 10 ms, because the desktop uses the same GPU. On the M5 Max, 3 of 663 pieces took 11 to 16 ms by the GPU's own clock, all others 11 ms or less.
4. The result lands in memory of LiftBLAS. When all of it is there, CPU threads compute C = beta C + alpha T.

**The GPU never writes into memory of the program.** After any failure (no memory, lost device, timeout) C is unchanged and the CPU does the product. If the result does not fit into the memory limit, C is written in blocks of whole columns, each one after its part is complete. The CPU then does only the columns that are left.

## What programs can use it

| Program calls | Works |
|---|---|
| `sgemm_`, `cblas_sgemm` from FlexiBLAS, OpenBLAS or another library | yes |
| the same names with 64-bit integers from `libflexiblas64`, `libopenblas64` and their variants on Fedora | yes, recognised by the file name. In another library of this kind, sizes beyond 2^31 are misread |
| `sgemm_64_`, `cblas_sgemm64_` (OpenBLAS with a suffix) | yes |
| `scipy_...` names of the OpenBLAS inside NumPy and SciPy wheels | yes |
| BLAS linked statically into the program, or found with `dlsym` (Julia, `ctypes`) | no |
| products that a BLAS library starts inside itself, such as LAPACK in OpenBLAS | no |
| `ssyrk`, which NumPy uses for `a @ a.T`, `sgemmt`, `strsm` and all others | no, CPU |
| FP64, FP16, complex numbers | no, CPU |

No FlexiBLAS hook is needed: programs reach FlexiBLAS through the same two names.

## What is different from a CPU BLAS

- **Rounding.** The last digits differ, as they do between two CPU libraries. The tests allow an error of (k + 4) times the FP32 precision, relative to the sum of |a b|. On the M5 Max the largest error in six square products up to 257 was 2.1e-7 in the same measure.
- **Repeatability.** The same product with the same memory limit gives the same bits on the same GPU. But the first large products of a program run on the CPU and later ones on the GPU, so two equal products in one program can differ in the last digits.
- **Subnormal numbers.** The M5 GPU treats numbers in A and B below 1.18e-38 as 0, and so it does with results of the product below that. OpenBLAS keeps them. Example: 1e-40 times 1e10 is 1e-30 on the CPU and 0 on the GPU. So the error of one product is below 1.18e-38 times the other factor, which matters only if that factor is huge. Subnormal numbers in C stay with beta = 1. A result of 0 can have the other sign (-0 instead of 0) if alpha is negative.
- **NaN, Inf, overflow.** The tests find them in the same places as with OpenBLAS. alpha is applied to the finished sum, so a sum that overflows stays Inf even if alpha is small. OpenBLAS did the same in the test.
- **Cost for products that stay on the CPU.** No difference was found: 200 NumPy products of 1024 x 1024 took 0.420 s without LiftBLAS and 0.432 s with it (medians of 9 alternating turns, single turns between 0.39 and 0.51 s). A cost of up to about 3 % cannot be ruled out by this.
- **Power.** Not measured.
- **Overlap.** BLAS forbids that C overlaps A or B. A program that does it anyway gets a wrong result from every library, and possibly a different wrong one from this library, above all when the CPU takes over in the middle.
- **Threads.** Products of several threads run on the GPU one after the other. A thread waits for its turn, even if the CPU would have been faster than waiting.
- **Names.** The library exports eight names of BLAS functions. A program that looks for one of them with `dlsym(RTLD_DEFAULT, ...)` finds it, even if no BLAS has it. Calling it then ends the program with a message.
- **fork().** A child of a process that has already used the GPU stays on the CPU. **It must end with `_exit()` or `exec()`**, as the children of Python's `multiprocessing` do. A normal `exit()` can hang in the Vulkan driver, which waits for threads that only the parent has. `LIFTBLAS=off`, or a fork before the first large product, avoids this. A child that is made before that can use the GPU.
- **Only the main thread starts Vulkan.** Products of other threads stay on the CPU until the main thread has made a large product of its own. So a program that calls BLAS only from other threads, a thread pool for example, does not use the GPU at all, unless you let its main thread make one large product first. The reason: if `main()` returned while another thread is starting Vulkan, the driver would crash the program. What is left is a program where another thread calls `exit()` during the start in the main thread, some 20 to 100 ms once per program.
- **Do not kill a program while a product runs, on an Apple M5 with a current Aurora kernel.** A GPU program that is killed, with Ctrl-C too, can stop the GPU until the next restart. This is a limit of the kernel and concerns every GPU program, see [linux#8957](https://github.com/aurora-silicon/linux/issues/8957). A fix is tested, but not merged. Let a running product finish first.

## Tests

`make check` works on any Linux computer. `make check-gpu` needs the matrix units and fails if a product comes back to the CPU. The tests compare with the product in double precision over all options and random shapes, with NaN and Inf, and check that nothing outside C is written. They also cover threads, `fork()`, cancelled threads, and calls while the program ends.

With a software driver such as lavapipe, 20 Vulkan functions fail on purpose, each one once at every place where it is called. `vkGetFenceStatus` and the query of the matrix shapes are not among them. **These injected faults, and forks and exits during a job, never run on a real GPU.** They abandon running jobs, which can stop the GPU (see above), and under macOS they are suspected of a kernel panic in the GPU driver. For the same reason the source does not compile for macOS.

On the M5 Max these tests ran on the matrix units: all options and random shapes, wrong arguments, special numbers, eight threads, a fork before the first product, a normal end of the program, `LIFTBLAS=auto`, and NumPy. The injected faults, the risky process cases, the program that loads the library in a thread, and programs with 64-bit integers ran only with lavapipe.

Two things have no test: the message when a BLAS function is called that no loaded library has, and that the paths of the profile are ignored in programs with raised rights.

Lavapipe, the software driver of Mesa, has cooperative matrices since Mesa 26.2, but not for FP32. So the CI uses a test build that replaces the matrix instruction by ordinary shader code. The instruction itself is tested only on real hardware.

## Not tested

- Any GPU with matrix units other than the M5 Max. The CI has none.
- Injected faults, a lost device, a timeout, and forks and exits during a job on a real GPU: only on a software driver, see above.
- A GPU that computes wrong only now and then. The self test at the start finds a broken driver, not a rare error later.
- Two programs that use the GPU for large products at the same time, and long runs of hours.
- Sleep and wake-up of the computer during a product.
- Programs with 64-bit integers and sizes beyond 2^31, NVIDIA and AMD drivers, x86 with a real GPU, big-endian computers (it does not compile there).
- PyTorch and other large programs. NumPy is tested.
- A missing barrier between the two shaders. When it is taken out, lavapipe still gives the right result, so no test shows that it is needed or that it works.

## Licence

BSD-3-Clause. The panels follow the well-known way of [GotoBLAS](https://dl.acm.org/doi/10.1145/1356052.1356053). No code was taken from other projects.
