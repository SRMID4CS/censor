"""Area (box-filter) resize with a deterministic CUDA backward (ledger B33, Phase 2).

`F.interpolate(mode='area')` is `adaptive_avg_pool2d`, whose CUDA backward has no deterministic kernel
(PyTorch warns under `use_deterministic_algorithms(True, warn_only=True)`). GIFD resizes every BigGAN output
256 -> 224 this way, so a GIFD-type GPU run was not repeatable. The same averaging is a pair of small matrix products
(row i of the matrix averages input cells [floor(i*n/m), ceil((i+1)*n/m)) — PyTorch's adaptive-pooling windows),
whose backward is a deterministic matmul.

Used only on CUDA with deterministic algorithms enabled; otherwise the original `F.interpolate` call runs unchanged
(CPU / golden captures, `deterministic: false`). The two paths are equal up to float summation order.
"""
import math

import torch
import torch.nn.functional as F

_MATRICES = {}


def area_matrix(n_in, n_out, device, dtype):
    """[n_out, n_in] averaging matrix of adaptive average pooling from n_in to n_out cells."""
    key = (n_in, n_out, str(device), dtype)
    if key not in _MATRICES:
        A = torch.zeros(n_out, n_in, dtype=torch.float64)
        for i in range(n_out):
            start, end = (i * n_in) // n_out, math.ceil((i + 1) * n_in / n_out)
            A[i, start:end] = 1.0 / (end - start)
        _MATRICES[key] = A.to(device=device, dtype=dtype)
    return _MATRICES[key]


def area_resize(x, size, force_matmul=False):
    """F.interpolate(x, size, mode='area') for x [..., H, W]; deterministic matmul form on CUDA under determinism."""
    if not (force_matmul or (x.is_cuda and torch.are_deterministic_algorithms_enabled())):
        return F.interpolate(x, size=size, mode='area')
    A_h = area_matrix(x.shape[-2], size[0], x.device, x.dtype)
    A_w = area_matrix(x.shape[-1], size[1], x.device, x.dtype)
    return A_h @ x @ A_w.transpose(0, 1)
