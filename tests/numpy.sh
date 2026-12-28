#!/bin/sh
# numpy.sh LIBRARY: NumPy finds its BLAS through a Python module that nobody else can see. Do the calls arrive, and are they right?
cd "$(dirname "$0")/.." || exit 1
out=$(LD_PRELOAD=$PWD/$1 LIFTBLAS=force LIFTBLAS_VERBOSE=1 "${PYTHON:-python3}" - 2>&1 <<'P'
import numpy as np
rng = np.random.default_rng(1)
for order in "CF":
    a = np.asarray(rng.integers(-8, 8, (301, 257)), np.float32, order=order)
    b = np.asarray(rng.integers(-8, 8, (257, 203)), np.float32, order=order)
    want = a.astype(np.int64) @ b.astype(np.int64)
    assert (a @ b == want).all() and (b.T @ a.T == want.T).all() and (a[::, :200] @ b[:200] == a[:, :200].astype(np.int64) @ b[:200].astype(np.int64)).all()
print("numpy", np.__version__, "right")
P
) || { echo "$out"; exit 1; }
echo "$out"
echo "$out" | grep -q "^liftblas: 6 products on the GPU, 0 came back"
