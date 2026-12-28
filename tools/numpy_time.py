# numpy_time.py: one program as it is, with all that belongs to it: python3 tools/numpy_time.py, then the same behind liftblas
import os
import time
import numpy as np

print("# numpy", np.__version__, "LIFTBLAS =", os.environ.get("LIFTBLAS", "not set"))
rng = np.random.default_rng(1)
for n, products in ((1024, 200), (2048, 60), (4096, 20), (8192, 6)):
    a, b = rng.random((n, n), np.float32), rng.random((n, n), np.float32)
    begin = time.perf_counter()
    for _ in range(products):
        c = a @ b
    seconds = time.perf_counter() - begin
    print(f"{n:6d} x {n:<6d} {products:4d} products {seconds:8.3f} s {2e-12 * n**3 * products / seconds:7.2f} TFLOPS")
