import numpy as np

from oskar_scene.voxel_votes import VoxelVotes


def test_each_view_votes_once_per_voxel_and_negative_coordinates_round_trip():
    votes = VoxelVotes(0.01)
    votes.add(np.array([[-0.004, 0.002, 0.001], [-0.006, 0.003, 0.009]]), wood=True)
    votes.add(np.array([[-0.004, 0.002, 0.001]]), wood=True)
    np.testing.assert_allclose(votes.centres(), [[-0.005, 0.005, 0.005]], atol=1e-12)
    assert votes.wood.tolist() == [2]


def test_ratio_uses_the_unmasked_views_and_radius_prunes():
    votes = VoxelVotes(0.1)
    for i in range(4):
        votes.add(np.array([[0.05, 0.05, 0.05], [5.05, 0.05, 0.05]]), wood=False)
        votes.add(np.array([[0.05, 0.05, 0.05]] + ([[5.05, 0.05, 0.05]] if i == 0 else [])),
                  wood=True)
    assert len(votes.points(min_ratio=0.5)) == 1
    assert len(votes.points()) == 2
    votes.keep_within([0.0, 0.0, 0.0], 1.0)
    assert len(votes) == 1
