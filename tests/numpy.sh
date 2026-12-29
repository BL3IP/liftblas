#!/bin/sh
# SPDX-License-Identifier: BSD-3-Clause
# numpy.sh LIBRARY: NumPy finds its BLAS through a Python module that nobody else can see. Do the calls arrive, and are they right?
cd "$(dirname "$0")/.." || exit 1
out=$(LD_PRELOAD=$PWD/$1 LIFTBLAS=force LIFTBLAS_VERBOSE=1 "${PYTHON:-python3}" - 2>&1 <<'P'
import numpy as np
rng = np.random.default_rng(1)
for order, real in ("C", np.float32), ("F", np.float32), ("C", np.float64), ("F", np.float64):
    a = np.asarray(rng.integers(-8, 8, (301, 257)), real, order=order)
    b = np.asarray(rng.integers(-8, 8, (257, 203)), real, order=order)
    want = a.astype(np.int64) @ b.astype(np.int64)
    assert (a @ b == want).all() and (b.T @ a.T == want.T).all() and (a[::, :200] @ b[:200] == a[:, :200].astype(np.int64) @ b[:200].astype(np.int64)).all()
print("numpy", np.__version__, "right")
P
) || { echo "$out"; exit 1; }
echo "$out"
echo "$out" | grep -q "^liftblas: 12 products on the GPU, 0 came back" || exit 1

# multiprocessing with fork, after a product in the parent: the children use the CPU and end with _exit()
[ "$FORK" = 1 ] || { echo "SKIPPED multiprocessing: set FORK=1, with a software driver only"; exit 0; }
LD_PRELOAD=$PWD/$1 LIFTBLAS=force OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 60 "${PYTHON:-python3}" - <<'P'
import multiprocessing as mp
import numpy as np
a = np.arange(90000, dtype=np.float32).reshape(300, 300) % 7
want = a.astype(np.int64) @ a.astype(np.int64)
def right(_):
    return bool((a @ a == want).all())
assert right(0)
with mp.get_context("fork").Pool(4) as pool:
    assert all(pool.map(right, range(16)))
p = mp.get_context("fork").Process(target=right, args=(0,))
p.start(); p.join()
assert p.exitcode == 0 and right(0)
print("multiprocessing with fork after a product: right")
P
