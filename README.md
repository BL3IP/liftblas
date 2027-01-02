# LiftBLAS

LiftBLAS runs the large matrix products of a Linux program, SGEMM and DGEMM, on the GPU, through Vulkan cooperative matrices. The GPU needs no FP64: DGEMM is computed with exact 8-bit integers, see "How DGEMM works". The program is not changed and not recompiled. All other calls go to the CPU BLAS as before, and so does every product that the GPU is not expected to do faster.

It was made for the Apple M5 Max under Linux, where the GPU has matrix units that OpenBLAS does not use.

## Results

One computer: Apple MacBook Pro (14-inch, M5 Max, 2026), kernel 7.4.0-m5dev-scaler, Vulkan driver from mesa-aurora 27.0.0. Fans under kernel control. "Fedora's" is OpenBLAS 0.3.34 as Fedora ships it, which is what people have. "Patched" is the same version with patches that are not in a release. It uses the CPU of the M5 better and **is the fairer measure of the GPU**.

**How the tables were taken:** whole calls with everything included, median of 9 turns, CPU and GPU alternating, matrices with normally distributed random numbers. Large and small shapes were measured in mixed order, because the GPU gets slower while it warms up. So every GPU call here comes right after a product on the CPU.

**DGEMM**

| Product | Fedora's, ms | patched, ms | GPU, ms | faster than Fedora's | faster than patched |
|---|---|---|---|---|---|
| 1024 x 1024 | 6.0 | 3.1 | 1.8 to 2.2 | 3.4 times | 1.4 times |
| 2048 x 2048 | 39.0 | 24.2 | 5.1 to 5.3 | 7.3 times | 4.7 times |
| 4096 x 4096 | 250.2 | 193.2 | 25.2 to 26.1 | 9.6 times | 7.7 times |
| 8192 x 8192 | 2302.3 | 1533.3 | 196.5 to 199.4 | 11.7 times | 7.7 times |

**SGEMM**

| Product | Fedora's, ms | patched, ms | GPU, ms | faster than Fedora's | faster than patched |
|---|---|---|---|---|---|
| 1536 x 1536 | 6.1 | 2.8 | 1.4 to 1.6 | 3.9 times | 2.0 times |
| 2048 x 2048 | 14.9 | 6.6 | 2.3 to 2.5 | 5.9 times | 2.9 times |
| 4096 x 4096 | 126.4 | 52.2 | 11.9 to 12.2 | 10.3 times | 4.4 times |
| 8192 x 8192 | 722.4 | 406.8 | 82.7 to 83.6 | 8.6 times | 4.9 times |

**What goes to the GPU with the built-in numbers for the M5 Max:** square products of ordinary numbers from 1040 on in DGEMM, and from 1029 on in SGEMM, and flat ones such as 4096 x 4096 x 256. In DGEMM the GPU was faster than the patched library at 768 and 1024 too, but these stay on the CPU, for two reasons:

- With CPU cores that OpenBLAS does not use by default, the CPU reached 1.15 TFLOPS in DGEMM. The GPU has to beat that, not the 0.7 to 0.8 of the tables.
- **After a break the GPU is slower.** At 1024 a call took 2.5 to 3.6 ms after a break of 8 to 200 ms, against 1.1 ms after a break of 1 ms. The numbers therefore contain a safety margin of 1.5, so that a program that multiplies only now and then does not lose. Not far above 1040 such a call can still be slower than 1.15 TFLOPS.

`liftblas-calibrate` replaces these numbers by those of your own CPU library, with a margin of 1.1 or more. DGEMM products of 768 x 768 can then go to the GPU.

**Two rates for one size:** at 2048, DGEMM on the GPU reaches 4.4 TFLOPS when one product follows the other, and 3.2 to 3.3 after a product on the CPU. After breaks of 8 to 200 ms it was 2.3 to 3.2 TFLOPS. The measurements after breaks come from a test build, their output is not in `results/`.

**Long runs:** these rates hold for a few seconds. Then the GPU gets slower. In SGEMM its clock was seen to fall from 1620 to about 1300 MHz (that output is not in `results/`). The cause is open: a limit of power, or heat. The same product again and again for 60 seconds, power of the whole computer in the last 20 seconds:

| Product | on | first 5 s, TFLOPS | last 20 s, TFLOPS | W | GFLOPS per watt |
|---|---|---|---|---|---|
| DGEMM 4096 x 4096 | GPU | 5.37 | 4.50 | 110.5 | 40.8 |
| DGEMM 8192 x 8192 | GPU | 5.57 | 4.28 | 103.8 | 41.3 |
| DGEMM 4096 x 4096 | CPU, patched | 0.73 | 0.73 | 47.1 | 15.4 |
| SGEMM 8192 x 8192 | GPU | 13.10 | 10.81 | 108.2 | 99.9 |

The same in a NumPy program (`a @ b` with FP32, Fedora's BLAS, one run each, with version 0.1):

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
LiftBLAS: v0.1.0-35-gf9564d7  

SGEMM:

| m x n x k | CPU, ms | GPU, ms | CPU, TFLOPS | GPU, TFLOPS | GPU is faster by | default |
|---|---|---|---|---|---|---|
| 256 x 256 x 256 | 0.07 | 0.24 | 0.51 | 0.14 | 0.27 | CPU |
| 512 x 512 x 512 | 0.26 | 0.20 | 1.02 | 1.33 | 1.30 | CPU |
| 768 x 768 x 768 | 0.89 | 0.34 | 1.02 | 2.66 | 2.61 | CPU |
| 1024 x 1024 x 1024 | 2.07 | 0.88 | 1.04 | 2.44 | 2.35 | CPU |
| 1536 x 1536 x 1536 | 6.08 | 1.56 | 1.19 | 4.63 | 3.89 | GPU |
| 2048 x 2048 x 2048 | 14.94 | 2.52 | 1.15 | 6.83 | 5.94 | GPU |
| 3000 x 3000 x 3000 | 44.40 | 5.67 | 1.22 | 9.53 | 7.83 | GPU |
| 4096 x 4096 x 4096 | 126.35 | 12.23 | 1.09 | 11.23 | 10.33 | GPU |
| 6000 x 6000 x 6000 | 260.50 | 34.46 | 1.66 | 12.54 | 7.56 | GPU |
| 8192 x 8192 x 8192 | 722.35 | 83.65 | 1.52 | 13.14 | 8.64 | GPU |
| 4096 x 4096 x 128 | 4.18 | 1.58 | 1.03 | 2.72 | 2.65 | CPU |
| 4096 x 4096 x 256 | 8.84 | 1.93 | 0.97 | 4.46 | 4.59 | GPU |
| 4096 x 4096 x 512 | 14.15 | 2.70 | 1.21 | 6.37 | 5.24 | GPU |
| 8192 x 8192 x 256 | 28.81 | 5.85 | 1.19 | 5.88 | 4.93 | GPU |
| 4096 x 128 x 4096 | 4.29 | 1.48 | 1.00 | 2.90 | 2.90 | CPU |
| 4096 x 256 x 4096 | 5.93 | 1.80 | 1.45 | 4.78 | 3.30 | GPU |
| 4096 x 512 x 4096 | 12.51 | 2.54 | 1.37 | 6.77 | 4.93 | GPU |
| 128 x 4096 x 4096 | 4.36 | 1.57 | 0.98 | 2.73 | 2.77 | CPU |
| 256 x 4096 x 4096 | 7.21 | 1.83 | 1.19 | 4.70 | 3.95 | GPU |
| 512 x 4096 x 4096 | 14.18 | 2.78 | 1.21 | 6.17 | 5.10 | GPU |
| 16384 x 512 x 512 | 7.79 | 1.74 | 1.10 | 4.93 | 4.47 | GPU |
| 512 x 512 x 16384 | 10.15 | 2.79 | 0.85 | 3.08 | 3.63 | GPU |

DGEMM:

| m x n x k | CPU, ms | GPU, ms | CPU, TFLOPS | GPU, TFLOPS | GPU is faster by | default |
|---|---|---|---|---|---|---|
| 256 x 256 x 256 | 0.11 | 0.55 | 0.29 | 0.06 | 0.21 | CPU |
| 512 x 512 x 512 | 0.76 | 0.67 | 0.35 | 0.40 | 1.14 | CPU |
| 768 x 768 x 768 | 2.37 | 1.44 | 0.38 | 0.63 | 1.65 | CPU |
| 1024 x 1024 x 1024 | 6.03 | 1.76 | 0.36 | 1.22 | 3.42 | CPU |
| 1536 x 1536 x 1536 | 19.35 | 3.82 | 0.38 | 1.90 | 5.07 | GPU |
| 2048 x 2048 x 2048 | 38.98 | 5.31 | 0.44 | 3.23 | 7.34 | GPU |
| 3000 x 3000 x 3000 | 102.63 | 11.22 | 0.53 | 4.81 | 9.15 | GPU |
| 4096 x 4096 x 4096 | 250.16 | 26.13 | 0.55 | 5.26 | 9.57 | GPU |
| 6000 x 6000 x 6000 | 944.09 | 86.00 | 0.46 | 5.02 | 10.98 | GPU |
| 8192 x 8192 x 8192 | 2302.33 | 196.54 | 0.48 | 5.59 | 11.71 | GPU |
| 4096 x 4096 x 128 | 10.93 | 4.25 | 0.39 | 1.01 | 2.57 | CPU |
| 4096 x 4096 x 256 | 22.91 | 5.29 | 0.38 | 1.62 | 4.33 | GPU |
| 4096 x 4096 x 512 | 43.20 | 5.97 | 0.40 | 2.88 | 7.24 | GPU |
| 8192 x 8192 x 256 | 61.00 | 12.11 | 0.56 | 2.84 | 5.04 | GPU |
| 4096 x 128 x 4096 | 8.90 | 4.16 | 0.48 | 1.03 | 2.14 | CPU |
| 4096 x 256 x 4096 | 17.17 | 4.75 | 0.50 | 1.81 | 3.61 | GPU |
| 4096 x 512 x 4096 | 42.07 | 6.33 | 0.41 | 2.71 | 6.64 | GPU |
| 128 x 4096 x 4096 | 11.15 | 4.34 | 0.39 | 0.99 | 2.57 | CPU |
| 256 x 4096 x 4096 | 22.11 | 5.01 | 0.39 | 1.71 | 4.41 | GPU |
| 512 x 4096 x 4096 | 41.73 | 6.48 | 0.41 | 2.65 | 6.44 | GPU |
| 16384 x 512 x 512 | 21.27 | 5.31 | 0.40 | 1.62 | 4.00 | GPU |
| 512 x 512 x 16384 | 20.10 | 5.17 | 0.43 | 1.66 | 3.89 | GPU |

</details>

<details><summary>All shapes against the patched OpenBLAS</summary>

model: Apple MacBook Pro (14-inch, M5 Max, 2026)  
kernel: 7.4.0-m5dev-scaler  
driver: mesa-aurora-vulkan-drivers-27.0.0-13.fc45.aurora.aarch64  
CPU library: OpenBLAS 0.3.34 with patches that are not in a release, sha256 3be69efaa68f59b1  
LiftBLAS: v0.1.0-35-gf9564d7  

SGEMM:

| m x n x k | CPU, ms | GPU, ms | CPU, TFLOPS | GPU, TFLOPS | GPU is faster by | default |
|---|---|---|---|---|---|---|
| 256 x 256 x 256 | 0.07 | 0.14 | 0.51 | 0.24 | 0.47 | CPU |
| 512 x 512 x 512 | 0.13 | 0.20 | 2.02 | 1.34 | 0.66 | CPU |
| 768 x 768 x 768 | 0.35 | 0.32 | 2.56 | 2.86 | 1.12 | CPU |
| 1024 x 1024 x 1024 | 0.77 | 0.44 | 2.80 | 4.92 | 1.76 | CPU |
| 1536 x 1536 x 1536 | 2.84 | 1.40 | 2.55 | 5.18 | 2.03 | GPU |
| 2048 x 2048 x 2048 | 6.64 | 2.33 | 2.59 | 7.37 | 2.85 | GPU |
| 3000 x 3000 x 3000 | 21.12 | 5.50 | 2.56 | 9.82 | 3.84 | GPU |
| 4096 x 4096 x 4096 | 52.17 | 11.88 | 2.63 | 11.57 | 4.39 | GPU |
| 6000 x 6000 x 6000 | 160.55 | 34.05 | 2.69 | 12.69 | 4.71 | GPU |
| 8192 x 8192 x 8192 | 406.85 | 82.73 | 2.70 | 13.29 | 4.92 | GPU |
| 4096 x 4096 x 128 | 1.70 | 1.53 | 2.53 | 2.81 | 1.11 | CPU |
| 4096 x 4096 x 256 | 3.04 | 1.85 | 2.83 | 4.64 | 1.64 | GPU |
| 4096 x 4096 x 512 | 6.08 | 2.56 | 2.83 | 6.70 | 2.37 | GPU |
| 8192 x 8192 x 256 | 12.29 | 5.16 | 2.79 | 6.67 | 2.38 | GPU |
| 4096 x 128 x 4096 | 1.84 | 1.30 | 2.33 | 3.30 | 1.42 | CPU |
| 4096 x 256 x 4096 | 3.40 | 1.65 | 2.52 | 5.21 | 2.07 | GPU |
| 4096 x 512 x 4096 | 6.36 | 2.37 | 2.70 | 7.26 | 2.69 | GPU |
| 128 x 4096 x 4096 | 1.82 | 1.28 | 2.36 | 3.36 | 1.43 | CPU |
| 256 x 4096 x 4096 | 3.35 | 1.63 | 2.56 | 5.28 | 2.06 | GPU |
| 512 x 4096 x 4096 | 6.58 | 2.40 | 2.61 | 7.14 | 2.74 | GPU |
| 16384 x 512 x 512 | 3.20 | 1.61 | 2.69 | 5.33 | 1.98 | GPU |
| 512 x 512 x 16384 | 4.19 | 2.20 | 2.05 | 3.90 | 1.90 | GPU |

DGEMM:

| m x n x k | CPU, ms | GPU, ms | CPU, TFLOPS | GPU, TFLOPS | GPU is faster by | default |
|---|---|---|---|---|---|---|
| 256 x 256 x 256 | 0.07 | 0.52 | 0.47 | 0.06 | 0.14 | CPU |
| 512 x 512 x 512 | 0.43 | 0.64 | 0.62 | 0.42 | 0.67 | CPU |
| 768 x 768 x 768 | 1.34 | 1.01 | 0.68 | 0.90 | 1.33 | CPU |
| 1024 x 1024 x 1024 | 3.06 | 2.22 | 0.70 | 0.97 | 1.38 | CPU |
| 1536 x 1536 x 1536 | 9.90 | 3.41 | 0.73 | 2.13 | 2.90 | GPU |
| 2048 x 2048 x 2048 | 24.25 | 5.14 | 0.71 | 3.34 | 4.72 | GPU |
| 3000 x 3000 x 3000 | 71.95 | 10.92 | 0.75 | 4.94 | 6.59 | GPU |
| 4096 x 4096 x 4096 | 193.23 | 25.20 | 0.71 | 5.45 | 7.67 | GPU |
| 6000 x 6000 x 6000 | 601.44 | 85.40 | 0.72 | 5.06 | 7.04 | GPU |
| 8192 x 8192 x 8192 | 1533.28 | 199.41 | 0.72 | 5.51 | 7.69 | GPU |
| 4096 x 4096 x 128 | 5.60 | 4.07 | 0.77 | 1.05 | 1.38 | CPU |
| 4096 x 4096 x 256 | 11.10 | 4.55 | 0.77 | 1.89 | 2.44 | GPU |
| 4096 x 4096 x 512 | 22.44 | 5.88 | 0.77 | 2.92 | 3.82 | GPU |
| 8192 x 8192 x 256 | 44.61 | 11.94 | 0.77 | 2.88 | 3.74 | GPU |
| 4096 x 128 x 4096 | 6.28 | 3.88 | 0.68 | 1.11 | 1.62 | CPU |
| 4096 x 256 x 4096 | 12.31 | 3.95 | 0.70 | 2.17 | 3.12 | GPU |
| 4096 x 512 x 4096 | 25.14 | 5.95 | 0.68 | 2.89 | 4.22 | GPU |
| 128 x 4096 x 4096 | 6.57 | 4.14 | 0.65 | 1.04 | 1.59 | CPU |
| 256 x 4096 x 4096 | 12.28 | 4.82 | 0.70 | 1.78 | 2.55 | GPU |
| 512 x 4096 x 4096 | 24.18 | 6.18 | 0.71 | 2.78 | 3.91 | GPU |
| 16384 x 512 x 512 | 11.80 | 4.45 | 0.73 | 1.93 | 2.65 | GPU |
| 512 x 512 x 16384 | 16.07 | 4.91 | 0.54 | 1.75 | 3.27 | GPU |

</details>

The raw files are in `results/`, made by `tools/measure.sh`, `tools/steady.c` (`make build/steady`), `tools/first.sh` (`make build/first`), `tools/numpy_time.py` and `tools/numpy_turns.sh`. `tools/table.sh` turns those of `measure.sh` into the long tables. All but the NumPy times were measured with commit f9564d7. The library changed in one place after that: with alpha 1 and beta 0, the last step of SGEMM now computes instead of only copying, so that it follows a program that flushes subnormal numbers to zero. Both versions took turns in one process, on squares from 1536 to 8192: the old one needs 1.001 to 1.034 times as long as the new one (`results/m5max-last-step.txt`), so the tables were not measured again.

## Use

```
make && sudo make install                 # or build the RPM, see below
liftblas-calibrate                        # once: measures this computer and the BLAS that your programs use
liftblas python3 my_program.py            # this program uses the GPU
LIFTBLAS_VERBOSE=1 liftblas python3 my_program.py   # and says how many products went there
```

**Calibrate with the BLAS library that your programs use.** Without an option, `liftblas-calibrate` takes the first of FlexiBLAS, OpenBLAS and libblas that it finds. `liftblas-calibrate -l /path/to/library.so` takes another one. A slower CPU library gives more products to the GPU. If you change the library, calibrate again. Do so too when the version number of Mesa changes: a profile is valid only for the driver version that it was measured with, and until then everything stays on the CPU, which `LIFTBLAS_VERBOSE=1` reports. For the M5 Max there are built-in numbers. They come from the fastest CPU library that was measured, see "Results". So with another library, Fedora's own OpenBLAS for example, they leave products on the CPU that the GPU would win, until `liftblas-calibrate` fits them to yours.

To build it you need a C compiler, make, glslang and the Vulkan headers. The tests also need the Vulkan loader and the development package of a BLAS (`openblas-devel` on Fedora, `libopenblas-dev` on Debian and Ubuntu). You need a Vulkan 1.3 driver with FP32 cooperative matrices to win anything. Without one, everything stays on the CPU. DGEMM also needs matrices of 8-bit integers without a sign and with 32-bit sums, 8 x 8 x 8 on 8 lanes or 16 x 16 x 16 on 32 lanes: its planes are laid out for 8 elements in each lane.

Installing changes nothing for programs that are started without `liftblas`. `sudo make uninstall` removes the installed files, and `rm -r ~/.cache/liftblas` the profile.

**From version 0.1:** a profile that `liftblas-calibrate` 0.1 wrote has no numbers for DGEMM, so DGEMM stays on the CPU. Calibrate again.

**Fedora package:** put a source archive into `~/rpmbuild/SOURCES` and run `rpmbuild -bb packaging/liftblas.spec`. The CI file shows the exact commands.

| Variable | Meaning |
|---|---|
| `LIFTBLAS` | `auto` (default), `off`, or `force`: every valid product goes to the GPU, for tests |
| `LIFTBLAS_VERBOSE` | `1`: a summary at the end and the reason if the GPU is not used. `2`: also one line per product, and why DGEMM did not do one of them on the GPU. Default: silent |
| `LIFTBLAS_MIN_SIZE` | products with a cube root of m n k below this stay on the CPU |
| `LIFTBLAS_MAX_MEMORY` | GPU memory that this library may own, in MiB, default 1024, copies of A and B included. A and B that the GPU reads in place do not count. It keeps the working memory until the program ends |
| `LIFTBLAS_TIMEOUT` | longest wait in ms for one job, and for the product of another thread, default 10000 |
| `LIFTBLAS_PROFILE` | another place for the profile |

`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and the CPU affinity also limit the threads of LiftBLAS (8 at most).

## Who gets a product

The time on both sides is estimated from m, n and k: the CPU by its best rate, the GPU by a cost per call, per byte of A and B, per byte of C, and per operation. `liftblas-calibrate` measures these numbers. It then raises a safety margin until every measured shape that goes to the GPU is at least 1.1 times faster there, with the median of 9 alternating runs and everything included. A GPU that was never measured gets nothing: Vulkan is started once to look at its name, and then not used.

Starting Vulkan takes longer than many products. So the first products stay on the CPU, until the time that the GPU would have saved is as long as the start.

**What the first products cost on the M5 Max**, once per program, for 200 x 200 results. Each row is what the first product of its kind took longer than a later one, in five programs. The checks with known products are included:

| | shader cache of Mesa filled | without the cache |
|---|---|---|
| start of Vulkan | 7.2 to 7.8 ms | 15.7 to 16.7 ms |
| first DGEMM product, normal numbers | 4.6 to 5.0 ms | 132 to 133 ms |
| then the first with small whole numbers | 0.8 to 1.7 ms | 45 ms |
| then the first with FP32 values | 1.1 to 1.2 ms | 84 to 85 ms |
| then the first with k = 7000 | 7.3 to 8.4 ms | 116 to 118 ms |

Mesa keeps translated shaders on disk, so the right column should only come up when a program uses them for the first time on a computer, or after an update of Mesa. The built-in numbers count 70 ms for the start of Vulkan and nothing for the shaders of DGEMM.

## How it works

1. A and B are made visible to the GPU without a copy, if the driver allows it. If not, for example for a file that is mapped read-only, they are copied.
2. One shader packs op(A) and op(B) into panels in GPU memory. It covers all transposes, both storage orders and all leading dimensions.
3. A second shader multiplies the panels with the matrix units. Work is submitted in pieces of about 10 ms, because the desktop uses the same GPU. On the M5 Max, 3 of 663 pieces took 11 to 16 ms by the GPU's own clock, all others 11 ms or less. That came from a test build whose output is not in `results/`. In the runs of the tables the CPU timed the longest piece at 13.8 and 20.3 ms.
4. The result lands in memory of LiftBLAS. When all of it is there, CPU threads compute C = beta C + alpha T.

**The GPU never writes into memory of the program.** After any failure (no memory, lost device, timeout) C is unchanged and the CPU does the product. If the result does not fit into the memory limit, C is written in blocks of whole columns, each one after its part is complete. The CPU then does only the columns that are left.

## How DGEMM works

The GPU has no FP64, but its matrix units multiply 8-bit integers without any error. So DGEMM takes another way than SGEMM:

1. One shader looks at every number of A and B and notes for each row of A and each column of B: the norm, the largest and the smallest exponent, and how many numbers are how large.
2. The CPU finds from these facts a power of two for each row and column, and the smallest number of moduli for which the promise below holds. This choice depends only on A and B and their shape. If there is none, the CPU library does the product. Nothing is written into C before this decision.
3. A and B are scaled and rounded to integers. For each modulus (256, 253, 251 ...), the GPU multiplies the remainders, which fit into 8 bits. Ordinary random numbers need about 15 to 17 of these products.
4. The Chinese remainder theorem gives the exact product of the integers back. It is rounded once, to nearest, also if the result is subnormal.

**The promise:** no entry of A B is further from the exact result than 2.000001 x 2^-53 times the same entry of |A| |B|, plus half of the smallest subnormal number if the result is subnormal. That does not depend on k. The usual bound for a CPU library is about k x 2^-53 times |A| |B|. After that comes C = beta C + alpha A B on the CPU, with its usual roundings. If the program flushes subnormal numbers to zero (`-ffast-math`, or `torch.set_flush_denormal`), only this last step does so too.

Products that go to the CPU for other reasons than their size: NaN or infinity in A or B, a result that may overflow, rows or columns with only subnormal numbers, k above 66051, m + n above 65535 (the M5 Max does not start more groups of threads at once), an alpha that is not finite, a rounding mode other than to nearest, and numbers of very different size where the promise would need more than 28 moduli.

**A check before the first use:** each number of moduli has shaders of its own, and k above 6144 has others again. A driver could translate one of them wrong and all others right. So before such a set of shaders works for a program the first time, it does a small product of which every bit is known. If one bit is wrong, the CPU does all DGEMM products of this program from then on.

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
- **Floating-point exceptions.** A program may trap them (`feenableexcept()`, `gfortran -ffpe-trap`), or look at their flags. LiftBLAS and the driver raise none that the program could notice. An overflow in C = beta C + alpha T is raised, if the thread of the program computes that part of C. What happens inside the product on the GPU raises nothing: a sum of SGEMM that overflows becomes Inf without a flag and without a trap. DGEMM gives products that may overflow to the CPU library.
- **Subnormal numbers.** DGEMM keeps them. In SGEMM the M5 GPU treats numbers in A and B below 1.18e-38 as 0, and so it does with results of the product below that. OpenBLAS keeps them. Example: 1e-40 times 1e10 is 1e-30 on the CPU and 0 on the GPU. So the error of one product is below 1.18e-38 times the other factor, which matters only if that factor is huge. Subnormal numbers in C stay with beta = 1.
- **Sign of zero.** With a negative alpha and beta = 0, a result of 0 can be 0 or -0. CPU libraries differ in that: the same OpenBLAS gave 0 on one computer and -0 on another. DGEMM on the GPU always gives 0. SGEMM can give either.
- **NaN, Inf, overflow.** The tests find them in the same places as with Fedora's OpenBLAS on the M5 Max. alpha is applied to the finished sum, so a sum that overflows stays Inf even if alpha is small. That OpenBLAS does the same. A CPU library can also multiply A or B by alpha first, and then such a result is another one: with the patched OpenBLAS, 1e-200 times 1e-200 with alpha = 1e200 is 1e-200, on the GPU it is 0.
- **Cost for products that stay on the CPU.** No difference was found: 200 NumPy products of 1024 x 1024 took 0.520 s without LiftBLAS, 0.525 s with it switched off, and 0.514 s with it (medians of 9 alternating turns, single turns between 0.50 and 0.64 s). An earlier series, not in `results/`, gave 0.420, 0.429 and 0.432 s. So a cost of up to about 3 % cannot be ruled out.
- **Power.** Measured for DGEMM at 4096 x 4096 on both, see "Long runs". For other sizes and for SGEMM there is no comparison with the CPU.
- **Overlap.** BLAS forbids that C overlaps A or B. A program that does it anyway gets a wrong result from every library, and possibly a different wrong one from this library, above all when the CPU takes over in the middle.
- **Threads.** Products of several threads run on the GPU one after the other. A thread waits for its turn, even if the CPU would have been faster than waiting. After `LIFTBLAS_TIMEOUT` it takes the CPU.
- **Names.** The library exports 16 names of BLAS functions. A program that looks for one of them with `dlsym(RTLD_DEFAULT, ...)` finds it, even if no BLAS has it. Calling it then ends the program with a message.
- **fork().** A child of a process that has already used the GPU stays on the CPU. **It must end with `_exit()` or `exec()`**, as the children of Python's `multiprocessing` do. A normal `exit()` can hang in the Vulkan driver, which waits for threads that only the parent has. `LIFTBLAS=off`, or a fork before the first large product, avoids this. A child that is made before that can use the GPU.
- **Only the main thread starts Vulkan.** Products of other threads stay on the CPU until the main thread has started it with a product of its own. So a program that calls BLAS only from other threads, a thread pool for example, does not use the GPU at all. To change that, let the main thread make large products until `LIFTBLAS_VERBOSE=1` reports the start. One is usually not enough: the start has to pay, see "Who gets a product". With the built-in numbers for the M5 Max a single product does that only from about 5400 x 5400 x 5400 for SGEMM and 4000 x 4000 x 4000 for DGEMM. The savings of smaller ones add up, those of other threads included. The reason: if `main()` returned while another thread is starting Vulkan, the driver would crash the program. What is left is a program where another thread calls `exit()` during the start in the main thread, some 20 to 100 ms once per program.
- **Products in the constructor of a library.** They are right, but they can be slow. In the main thread, the first one can wait for a driver that needs the lock of the dynamic loader: with lavapipe the start gave up after 10 s (`LIFTBLAS_TIMEOUT`), and the CPU did the product. In another thread, each product can wait as long for its turn.
- **Do not kill a program while a product runs, on an Apple M5 with an Aurora kernel before 7.4.0-aurora29.** There, a GPU program that is killed, with Ctrl-C too, can stop the GPU until the next restart. This concerns every GPU program, see [linux#8957](https://github.com/aurora-silicon/linux/issues/8957). Later kernels have the fix, [linux#9067](https://github.com/aurora-silicon/linux/pull/9067). LiftBLAS itself was not yet killed on one of them as a test. `uname -r` shows the version.

## Tests

`make check` works on any Linux computer. `make check-gpu` needs the matrix units and fails if a product comes back to the CPU. The tests compare with the product in double precision over all options and random shapes, with NaN and Inf, and check that nothing outside C is written. They also cover floating-point traps and flags, threads, `fork()`, cancelled threads, products in the constructor of a library, calls while the program ends, and programs with a decimal comma.

DGEMM has tests of its own: every step on the GPU against a model with integers, bit for bit; the accuracy rule on 602 difficult inputs against exact fractions; and the same bits with any number of threads and blocks. `tests/oracle.py` prints a checksum of all its results. With the seeds 1, 2 and 3 the M5 Max and lavapipe gave the same three.

With a software driver such as lavapipe, 20 Vulkan functions fail on purpose, each one once at every place where it is called. `vkGetFenceStatus` and the query of the matrix shapes are not among them. **These injected faults, and forks and exits during a job, never run on a real GPU.** They abandon running jobs, which can stop the GPU (see above), and under macOS they are suspected of a kernel panic in the GPU driver. For the same reason the source does not compile for macOS.

On the M5 Max these tests ran on the matrix units: all options and random shapes, wrong arguments, special numbers, eight threads, a fork before the first product, a normal end of the program, a library loaded by a thread, `LIFTBLAS=auto`, and NumPy. The injected faults, the risky process cases, and programs with 64-bit integers ran only with lavapipe.

No test covers the message when a BLAS function is called that no loaded library has, the check that imported memory is coherent, and the rule that programs with raised rights ignore the variables and paths. The list of what is not tested at all follows below.

Lavapipe, the software driver of Mesa, has cooperative matrices since Mesa 26.2, but not for FP32. So the CI uses a test build that replaces the matrix instruction by ordinary shader code. It also makes fewer tries of the slow DGEMM tests (`SHORT=1`), because it has small computers. The instruction itself is tested only on real hardware.

## Not tested

- Any GPU with matrix units other than the M5 Max. The CI has none.
- Injected faults, a lost device, a timeout, and forks and exits during a job on a real GPU: only on a software driver, see above.
- A GPU that computes wrong only now and then. The known products at the start and before the first use of each set of shaders find a broken driver, not a rare error later. Nor do they find every wrong shader: of 31 mistakes that were put into the shaders of DGEMM on purpose they found 28 (that output is not in `results/`). The tests of `tests/run.sh` found all 31: run them after an update of the driver if you want more certainty.
- Two programs that use the GPU for large products at the same time, and long runs of hours.
- Sleep and wake-up of the computer during a product.
- Sizes beyond 2^31 with 64-bit integers. LiftBLAS recognises libraries with 64-bit integers under the plain names only by their file name. With one that it does not know, such a product could be wrong.
- Programs with 64-bit integers on a real GPU, AMD drivers, x86 with a real GPU, big-endian computers (it does not compile there).
- PyTorch and other large programs. NumPy is tested.
- NVIDIA cards. The driver 620.85.02 lists no FP32 matrix shape for an RTX 5080 Laptop GPU, so LiftBLAS should leave everything on the CPU there. For NVIDIA cards the CUDA Toolkit has [NVBLAS](https://docs.nvidia.com/cuda/nvblas/index.html), which redirects SGEMM and other BLAS calls to the GPU in a similar way, but only under their Fortran names (`sgemm_`, `sgemm`), not `cblas_sgemm`.
- A missing barrier between the two shaders. When it is taken out, lavapipe still gives the right result, so no test shows that it is needed or that it works.

## Licence

BSD-3-Clause. The panels follow the well-known way of [GotoBLAS](https://dl.acm.org/doi/10.1145/1356052.1356053). No code was taken from other projects.
