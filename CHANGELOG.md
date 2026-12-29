# Changes

## 0.2.0

- **DGEMM on the GPU**, on GPUs without FP64 too. Every entry of the product keeps a promise about its error, or the CPU library does the product. See "How DGEMM works" in the README. SGEMM works as before.
- `liftblas-calibrate` measures DGEMM too. A profile from 0.1 stays valid for SGEMM, but with it DGEMM stays on the CPU. Run `liftblas-calibrate` again, or delete the profile to get the built-in numbers for the M5 Max.
- The built-in numbers for the M5 Max contain DGEMM.
- A program that looks at the floating-point flags or at errno no longer sees what LiftBLAS and the driver raised there. In 0.1, SGEMM could leave the flag "inexact" after an exact product.
- SGEMM with alpha 1 and beta 0 follows a program that flushes subnormal numbers to zero, also with a driver that keeps them. In 0.1 it only copied the result of the GPU.
- LiftBLAS enables the Vulkan feature `maintenance4`, which its shaders use, and leaves a device without it alone.
- `tools/steady.c` measures the rate and the power over a longer time. `tools/table.sh` prints one table for each precision.
- Tests: all tests of the library run for both precisions. New ones check each step of DGEMM bit for bit, and the promise with exact fractions.

## 0.1.0

- First version: SGEMM.
