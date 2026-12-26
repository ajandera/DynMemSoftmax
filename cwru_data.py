"""Measured 12 kHz drive-end vibration, 0.007-inch inner-race fault."""
from pathlib import Path

import numpy as np
from scipy.io import loadmat

RECORDS = (105, 106, 107, 108)
DEFAULT_DIR = Path(__file__).resolve().parent / "cwru"


def record_windows(record, count, length, directory=DEFAULT_DIR):
    """Return standardized, contiguous windows and one-hot amplitude-excursion targets."""
    if count <= 0 or length <= 0:
        raise ValueError("Window count and length must both be positive")
    path = Path(directory) / f"{record}.mat"
    if not path.is_file():
        raise FileNotFoundError(f"Missing measured CWRU record {path}. Run fetch.py from review/.")
    key = f"X{record}_DE_time"
    mat = loadmat(path, variable_names=[key])
    if key not in mat:
        raise ValueError(f"{path} lacks the drive-end channel {key}")
    samples = np.asarray(mat[key]).squeeze()
    needed = count * length
    if samples.ndim != 1 or samples.size < needed:
        raise ValueError(f"{path}: expected a vector containing at least {needed} samples")
    windows = samples[:needed].reshape(count, length, 1)
    if not np.isfinite(windows).all():
        raise ValueError(f"Nonfinite samples in {path}")
    x = (windows - windows.mean(axis=1, keepdims=True)) / (windows.std(axis=1, keepdims=True) + 1e-8)
    target = np.abs(x[:, :, 0]) > 1.2
    return x, np.stack((~target, target), axis=-1).astype(float)


def load_cwru_bearing_dataset(seq_len=150, num_obs=40, directory=DEFAULT_DIR):
    """Keep the original total window count, distributing it across loads in record order."""
    if num_obs <= 0:
        raise ValueError("num_obs must be positive")
    base, extra = divmod(num_obs, len(RECORDS))
    parts = []
    for index, record in enumerate(RECORDS):
        count = base + int(index < extra)
        if count:
            parts.append(record_windows(record, count, seq_len, directory))
    return tuple(np.concatenate(arrays) for arrays in zip(*parts))
