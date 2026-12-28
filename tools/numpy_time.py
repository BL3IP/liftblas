# SPDX-License-Identifier: BSD-3-Clause
# numpy_time.py [SIZE PRODUCTS]: one program as it is, with all that belongs to it: python3 tools/numpy_time.py, then the same behind liftblas
import os
import sys
import time
import numpy as np

work = ((int(sys.argv[1]), int(sys.argv[2])),) if len(sys.argv) == 3 else ((1024, 200), (2048, 60), (4096, 20), (8192, 6))
preloaded = "libliftblas" in os.environ.get("LD_PRELOAD", "")
print("# numpy", np.__version__, "with" if preloaded else "without", "LiftBLAS, LIFTBLAS =", os.environ.get("LIFTBLAS", "not set"))
rng = np.random.default_rng(1)
for n, products in work:
    a, b = rng.random((n, n), np.float32), rng.random((n, n), np.float32)
    begin = time.perf_counter()
    for _ in range(products):
        c = a @ b
    seconds = time.perf_counter() - begin
    print(f"{n:6d} x {n:<6d} {products:4d} products {seconds:8.3f} s {2e-12 * n**3 * products / seconds:7.2f} TFLOPS")
