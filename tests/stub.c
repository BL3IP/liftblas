/* SPDX-License-Identifier: BSD-3-Clause */
/* A CPU library for tests that computes nothing: it only tells which of its functions was called last. */
#define NAME(name) __attribute__((visibility("default"))) void name(void) { stub_called = #name; }
__attribute__((visibility("default"))) const char *stub_called = "";
NAME(sgemm_) NAME(cblas_sgemm) NAME(sgemm_64_) NAME(cblas_sgemm64_)
NAME(scipy_sgemm_) NAME(scipy_cblas_sgemm) NAME(scipy_sgemm_64_) NAME(scipy_cblas_sgemm64_)
NAME(dgemm_) NAME(cblas_dgemm) NAME(dgemm_64_) NAME(cblas_dgemm64_)
NAME(scipy_dgemm_) NAME(scipy_cblas_dgemm) NAME(scipy_dgemm_64_) NAME(scipy_cblas_dgemm64_)
