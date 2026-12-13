"""Per-voxel counts of how many views saw a point there, and how many saw wood."""

from __future__ import annotations

import numpy as np

_BITS = 21
_OFFSET = 1 << (_BITS - 1)
_MASK = (1 << _BITS) - 1


def _pack(cells):
    c = (cells + _OFFSET).astype(np.int64)
    return (c[:, 0] << (2 * _BITS)) | (c[:, 1] << _BITS) | c[:, 2]


def _unpack(keys):
    cells = np.stack([(keys >> (2 * _BITS)) & _MASK, (keys >> _BITS) & _MASK, keys & _MASK],
                     axis=1)
    return cells - _OFFSET


class VoxelVotes:
    """Each view counts once per voxel, however many of its points fall there."""

    def __init__(self, leaf):
        self.leaf = float(leaf)
        self.keys = np.zeros(0, dtype=np.int64)
        self.wood = np.zeros(0, dtype=np.int64)
        self.seen = np.zeros(0, dtype=np.int64)

    def __len__(self):
        return len(self.keys)

    def add(self, points, wood):
        if not len(points):
            return
        keys = np.unique(_pack(np.floor(np.asarray(points) / self.leaf).astype(np.int64)))
        ones = np.ones(len(keys), dtype=np.int64)
        zeros = np.zeros(len(keys), dtype=np.int64)
        merged, inverse = np.unique(np.concatenate([self.keys, keys]), return_inverse=True)
        self.wood = np.bincount(inverse, np.concatenate([self.wood, ones if wood else zeros]),
                                len(merged)).astype(np.int64)
        self.seen = np.bincount(inverse, np.concatenate([self.seen, zeros if wood else ones]),
                                len(merged)).astype(np.int64)
        self.keys = merged

    def centres(self):
        return (_unpack(self.keys) + 0.5) * self.leaf

    def keep_within(self, centre, radius):
        near = np.linalg.norm(self.centres() - np.asarray(centre), axis=1) <= radius
        self.keys, self.wood, self.seen = self.keys[near], self.wood[near], self.seen[near]

    def points(self, min_views=1, min_ratio=0.0):
        """Voxel centres seen as wood by min_views views, and as wood in at least
        min_ratio of the views that saw anything there. Voxels only the wood
        clouds reached count as all wood."""
        keep = self.wood >= max(1, int(min_views))
        if min_ratio > 0.0:
            total = np.maximum(self.seen, self.wood)
            keep &= self.wood >= min_ratio * total
        return self.centres()[keep]
