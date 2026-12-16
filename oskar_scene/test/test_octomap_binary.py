import numpy as np

from oskar_scene.octomap_binary import decode_occupied, encode_occupied, voxel_keys


def test_round_trip_gives_the_voxel_centres():
    points = np.array([[0.011, -0.013, 1.0], [0.012, -0.011, 1.005], [-0.5, 0.3, 0.02],
                       [2.0, -1.0, 0.5]])
    data = encode_occupied(points, 0.02)
    centres = decode_occupied(data, 0.02)
    expected = (np.floor(points / 0.02) + 0.5) * 0.02
    expected = np.unique(expected.round(6), axis=0)
    np.testing.assert_allclose(np.unique(centres.round(6), axis=0), expected)


def test_empty_and_single_voxel_sizes():
    assert encode_occupied(np.zeros((0, 3)), 0.02) == b''
    # One voxel: 16 levels, two bytes each.
    assert len(encode_occupied([[0.0, 0.0, 0.0]], 0.02)) == 32
    assert len(voxel_keys([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0]], 0.02)) == 1
