/* SPDX-License-Identifier: BSD-3-Clause */
/* The tests are compiled twice: for SGEMM, and with -DDOUBLE for DGEMM. */
#ifndef REAL_H
#define REAL_H
#include <float.h>
#ifdef DOUBLE
typedef double real;
#define GEMM dgemm_
#define C_GEMM cblas_dgemm
#define REAL_EPSILON DBL_EPSILON
#define REAL_MIN DBL_MIN
#define ONLY(single, twice) twice
#else
typedef float real;
#define GEMM sgemm_
#define C_GEMM cblas_sgemm
#define REAL_EPSILON FLT_EPSILON
#define REAL_MIN FLT_MIN
#define ONLY(single, twice) single
#endif
#define TEXT_(x) #x
#define TEXT(x) TEXT_(x)
typedef void c_gemm(int, int, int, int, int, int, real, const real *, int, const real *, int, real, real *, int);
c_gemm C_GEMM;
#endif
