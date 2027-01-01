"""One BLAS thread per process. Import this before NumPy in every script.

The runs use many processes, and the results stay identical between runs.
"""
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
