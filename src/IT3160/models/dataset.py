"""PyTorch Dataset and DataLoader for HDF5 chess tensor records.

Supports fast contiguous/block-shuffled batch reads via ``__getitems__`` and
``BlockShuffleBatchSampler`` to avoid decompressing a gzip HDF5 chunk per row.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


class ChessTensorDataset(Dataset):
    """Memory-efficient HDF5 dataset for chess policy training.

    File handles are opened lazily upon the first request inside each worker
    process to guarantee thread/process safety in multi-worker DataLoaders.
    """

    def __init__(
        self,
        h5_path: str | Path,
        limit: Optional[int] = None,
        piece_only: bool = False,
    ):
        self.h5_path = str(Path(h5_path).resolve())
        if not Path(self.h5_path).is_file():
            raise FileNotFoundError(f"HDF5 file not found: {self.h5_path}")

        with h5py.File(self.h5_path, "r") as f:
            total_rows = int(f["y"].shape[0])
            raw_channels = int(f["x"].shape[1])

        self.piece_only = bool(piece_only)
        self.in_channels = 12 if self.piece_only else raw_channels
        if limit is not None and limit > 0:
            self._length = min(total_rows, limit)
        else:
            self._length = total_rows

        self._file: Optional[h5py.File] = None
        self._x = None
        self._y = None
        self._legal_mask = None
        self._phase = None

    def _ensure_open(self) -> None:
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r")
            self._x = self._file["x"]
            self._y = self._file["y"]
            self._legal_mask = self._file["legal_mask"]
            self._phase = self._file["phase"]

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= self._length:
            raise IndexError(f"Index {idx} out of range for dataset length {self._length}")

        self._ensure_open()

        x_raw = self._x[idx]
        if self.piece_only:
            x_raw = x_raw[:12]
        y_raw = self._y[idx]
        mask_raw = self._legal_mask[idx]
        phase_raw = self._phase[idx]

        x = torch.from_numpy(np.array(x_raw, copy=True)).float()
        y = torch.tensor(int(y_raw), dtype=torch.long)
        legal_mask = torch.from_numpy(np.array(mask_raw, copy=True)).bool()
        phase = torch.tensor(int(phase_raw), dtype=torch.long)

        return x, y, legal_mask, phase

    def __getitems__(self, indices: Sequence[int]):
        """Fast batch fetch: contiguous slices perform a single HDF5 chunk read."""
        self._ensure_open()
        idx_arr = np.asarray(indices, dtype=np.int64)
        if len(idx_arr) == 0:
            return []

        if (idx_arr < 0).any() or (idx_arr >= self._length).any():
            raise IndexError("Batch index out of range")

        # Fast path: contiguous increasing slice (or permutation of a contiguous range)
        lo = int(idx_arr.min())
        hi = int(idx_arr.max())
        if hi - lo + 1 == len(idx_arr) and len(np.unique(idx_arr)) == len(idx_arr):
            x_raw = self._x[lo : hi + 1]
            y_raw = self._y[lo : hi + 1]
            mask_raw = self._legal_mask[lo : hi + 1]
            phase_raw = self._phase[lo : hi + 1]
            rel = idx_arr - lo
            if not np.array_equal(rel, np.arange(len(idx_arr))):
                x_raw = x_raw[rel]
                y_raw = y_raw[rel]
                mask_raw = mask_raw[rel]
                phase_raw = phase_raw[rel]
        else:
            # General path: sort for h5py fancy indexing (required ascending), then restore order
            order = np.argsort(idx_arr, kind="stable")
            sorted_idx = idx_arr[order]
            unique_idx, inverse = np.unique(sorted_idx, return_inverse=True)
            x_u = self._x[unique_idx]
            y_u = self._y[unique_idx]
            mask_u = self._legal_mask[unique_idx]
            phase_u = self._phase[unique_idx]
            inv_order = np.empty_like(order)
            inv_order[order] = np.arange(len(order))
            remap = inverse[inv_order]
            x_raw = x_u[remap]
            y_raw = y_u[remap]
            mask_raw = mask_u[remap]
            phase_raw = phase_u[remap]

        if self.piece_only:
            x_raw = x_raw[:, :12]

        x_t = torch.from_numpy(np.ascontiguousarray(x_raw)).float()
        y_t = torch.from_numpy(np.ascontiguousarray(y_raw, dtype=np.int64))
        mask_t = torch.from_numpy(np.ascontiguousarray(mask_raw, dtype=np.bool_))
        phase_t = torch.from_numpy(np.ascontiguousarray(phase_raw, dtype=np.int64))
        return [(x_t[i], y_t[i], mask_t[i], phase_t[i]) for i in range(len(idx_arr))]

    def __del__(self) -> None:
        if getattr(self, "_file", None) is not None:
            try:
                self._file.close()
            except Exception:
                pass


class BlockShuffleBatchSampler(Sampler[list[int]]):
    """Shuffle contiguous blocks of indices (aligned with HDF5 chunk reads).

    Each batch is drawn from a single contiguous block (with row order shuffled
    inside the block), while block order is freshly shuffled every epoch.
    """

    def __init__(
        self,
        num_samples: int,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
    ):
        self.num_samples = int(num_samples)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._epoch = 0

    def __len__(self) -> int:
        return (self.num_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        blocks = [
            (start, min(self.num_samples, start + self.batch_size))
            for start in range(0, self.num_samples, self.batch_size)
        ]
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self._epoch)
            self._epoch += 1
            order = rng.permutation(len(blocks))
            for idx in order:
                lo, hi = blocks[int(idx)]
                perm = rng.permutation(hi - lo) + lo
                yield perm.tolist()
        else:
            for lo, hi in blocks:
                yield list(range(lo, hi))


def create_dataloader(
    h5_path: str | Path,
    batch_size: int = 256,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    limit: Optional[int] = None,
    *,
    block_shuffle: bool = True,
    piece_only: bool = False,
    seed: int = 0,
) -> DataLoader:
    """Create a high-performance DataLoader from an HDF5 tensor file."""
    dataset = ChessTensorDataset(h5_path, limit=limit, piece_only=piece_only)
    if block_shuffle:
        batch_sampler = BlockShuffleBatchSampler(
            len(dataset), batch_size=batch_size, shuffle=shuffle, seed=seed,
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=pin_memory and torch.cuda.is_available(),
            persistent_workers=(num_workers > 0),
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )
