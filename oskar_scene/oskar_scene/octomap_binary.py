"""Encode occupied voxels as an octomap OcTree in octomap's binary stream format."""

from __future__ import annotations

import numpy as np

TREE_DEPTH = 16
TREE_MAX_VAL = 32768


def voxel_keys(points, resolution):
    """Unique octomap keys (N x 3, int) of the voxels holding the points."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    keys = np.floor(points / resolution).astype(np.int64) + TREE_MAX_VAL
    keys = keys[np.all((keys >= 0) & (keys < 2 * TREE_MAX_VAL), axis=1)]
    return np.unique(keys, axis=0)


def _child_index(keys, bit):
    return (((keys[:, 0] >> bit) & 1)
            | (((keys[:, 1] >> bit) & 1) << 1)
            | (((keys[:, 2] >> bit) & 1) << 2))


def _write_node(keys, bit, out):
    """keys: voxels below this node; bit: key bit that picks the child."""
    index = _child_index(keys, bit)
    groups = [keys[index == i] for i in range(8)]
    codes = 0
    for i, group in enumerate(groups):
        if not len(group):
            continue
        # Pair value 3: inner node, 2: occupied leaf, 1: free leaf (octomap's readBinaryNode).
        codes |= (3 if bit > 0 else 2) << (2 * i)
    out.append(codes & 0xFF)
    out.append(codes >> 8)
    if bit > 0:
        for group in groups:
            if len(group):
                _write_node(group, bit - 1, out)


def encode_occupied(points, resolution):
    """Binary OcTree data with every voxel holding a point occupied, all else unknown."""
    keys = voxel_keys(points, resolution)
    out = bytearray()
    if len(keys):
        _write_node(keys, TREE_DEPTH - 1, out)
    return bytes(out)


def decode_occupied(data, resolution):
    """Centres of the occupied leaves in encode_occupied's output; for tests."""
    data = bytes(data)
    position = 0
    centres = []

    def read(key, bit):
        nonlocal position
        codes = data[position] | (data[position + 1] << 8)
        position += 2
        inner = []
        for i in range(8):
            pair = (codes >> (2 * i)) & 3
            child = key | (((i & 1) << bit), ((i >> 1 & 1) << bit), ((i >> 2 & 1) << bit))
            if pair == 3:
                inner.append(child)
            elif pair == 2:
                centres.append(child)
        for child in inner:
            read(child, bit - 1)

    class Key(tuple):
        def __or__(self, other):
            return Key(a | b for a, b in zip(self, other))

    if data:
        read(Key((0, 0, 0)), TREE_DEPTH - 1)
    keys = np.array(centres, dtype=np.float64).reshape(-1, 3)
    return (keys - TREE_MAX_VAL + 0.5) * resolution
