"""Лабораторные задания по NumPy (темы 1 и 1.1)."""
import time
import numpy as np
from scipy import sparse


def run():
    rng = np.random.default_rng(42)
    a32 = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    print("1.1 sum:", a32.sum(), "exact:", 0.6)
    print("1.2 eps:", np.finfo(np.float32).eps, np.finfo(np.float64).eps)
    print("1.3 cancellation:", (np.float64(1.0000001) - 1) - 0.0000001)

    a = np.arange(20).reshape(4, 5)
    print("2.1 row:", a[1], "column:", a[:, 3], "subarray:", a[1:4, 2:5])
    print("2.2 fancy:", a[np.ix_([0, 2, 3], [1, 4])])
    a = a - 10
    a[a < 0] = 0
    print("2.3 nonnegative:\n", a)
    print("2.4 broadcast:\n", np.arange(4).reshape(4, 1) + np.arange(5).reshape(1, 5))

    mm = np.memmap("numpy_map.dat", mode="w+", dtype="float64", shape=(1000, 1000))
    mm[:] = rng.random(mm.shape)
    print("3.1 row/column:", mm[5, :5], mm[:5, 5])
    for axis in (0, 1):
        start = time.perf_counter()
        total = sum(mm[i, :].sum() for i in range(1000)) if axis else sum(mm[:, i].sum() for i in range(1000))
        print("3.2 traversal", "columns" if axis == 0 else "rows", round(time.perf_counter()-start, 4), total)
    del mm

    small = sparse.random(5, 5, density=.2, format="csr", random_state=42)
    print("4.1 formats:\n", small.toarray(), small.tocoo(), small.tocsc())
    print("4.2 sparse @ vector:", small @ np.ones(5))
    big = sparse.random(1000, 1000, density=.01, format="csr", random_state=42)
    dense = big.toarray()
    x = np.ones(1000)
    for label, matrix in (("sparse", big), ("dense", dense)):
        t = time.perf_counter()
        for _ in range(20):
            matrix @ x
        print("4.3", label, "seconds", (time.perf_counter()-t)/20)

    # Cython companion is in cython_sum.pyx; install/build notes are in README.
    values = np.arange(10_000_000, dtype=np.float64)
    started = time.perf_counter()
    python_sum = sum(x*x for x in values)
    print("5.1 Python sumsq:", python_sum, "seconds", time.perf_counter()-started)
    try:
        from cython_sum import sum_squares
        started = time.perf_counter()
        cython_result = sum_squares(values)
        print("5.2 Cython sumsq:", cython_result, "seconds", time.perf_counter()-started)
    except ImportError:
        print("5.2 Build cython_sum first: python setup.py build_ext --inplace")

    # Sparse duplicate coordinates are summed by COO -> CSR conversion.
    rows = np.array([0, 0, 1, 1]); cols = np.array([1, 1, 0, 1]); data = np.array([2., 3., 4., 5.])
    coo = sparse.coo_matrix((data, (rows, cols)), shape=(2, 2)).tocsr()
    print("6 duplicates summed:", coo.toarray())
    print("7.1 diagonal sparse solve:", sparse.linalg.spsolve(sparse.eye(3, format="csc")*2, np.ones(3)))
    print("7.2 sparse transpose:", coo.T.toarray())
    print("8.1 CSR bytes:", big.data.nbytes + big.indices.nbytes + big.indptr.nbytes,
          "dense bytes:", dense.nbytes)
    print("8.2 density/time table:")
    for density in [0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]:
        matrix = sparse.random(2000, 2000, density=density, format="csr", random_state=42)
        vector = np.ones(2000)
        started = time.perf_counter()
        for _ in range(10):
            matrix @ vector
        sparse_time = (time.perf_counter() - started) / 10
        dense_matrix = matrix.toarray()
        started = time.perf_counter()
        for _ in range(10):
            dense_matrix @ vector
        dense_time = (time.perf_counter() - started) / 10
        print(density, sparse_time, dense_time)
    # Large memmap: only small slices are read for min/max/mean.
    large = np.memmap("big.dat", mode="w+", dtype="float32", shape=(50000, 200))
    large[:] = rng.random(large.shape, dtype=np.float32)
    print("7.1 file bytes", large.nbytes, "expected", 50000 * 200 * 4)
    print("7.2 partial stats", float(large[:10].min()), float(large[:10].max()),
          float(large[:10].mean()))
    del large
    left = rng.random(1_000_000)
    right = rng.random(1_000_000)
    for label, fn in [
        ("Python list", lambda: [(x + y) / (x - y + 1) for x, y in zip(left.tolist(), right.tolist())]),
        ("NumPy", lambda: (left + right) / (left - right + 1)),
        ("NumPy out", lambda: np.divide(left + right, left - right + 1, out=np.empty_like(left))),
    ]:
        started = time.perf_counter()
        result = fn()
        print("7.3", label, time.perf_counter() - started)
        del result


if __name__ == "__main__":
    run()
