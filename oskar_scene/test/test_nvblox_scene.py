import numpy as np

from oskar_scene.nvblox_scene_node import UNOBSERVED, occupied_points


def test_occupied_points_keeps_observed_near_surface_voxels_at_their_positions():
    grid = np.full((3, 4, 5), UNOBSERVED, dtype=np.float32)
    grid[1, 2, 3] = -0.04   # inside an obstacle
    grid[2, 0, 0] = 0.02    # at the surface
    grid[0, 3, 4] = 0.50    # free space
    points = occupied_points(grid.ravel(), grid.shape, (1.0, -1.0, 0.5), 0.05, 0.03)
    assert sorted(map(tuple, points.round(3))) == [(1.05, -0.9, 0.65), (1.1, -1.0, 0.5)]


def test_occupied_points_of_an_unobserved_grid_is_empty():
    grid = np.full((2, 2, 2), UNOBSERVED, dtype=np.float32)
    assert occupied_points(grid.ravel(), grid.shape, (0, 0, 0), 0.05, 0.03).shape == (0, 3)
