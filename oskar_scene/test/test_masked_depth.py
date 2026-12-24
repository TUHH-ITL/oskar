import numpy as np

from oskar_scene.masked_depth_node import mask_depth


def test_mask_depth_zeroes_pixels_outside_the_mask_and_keeps_the_input():
    depth = np.full((2, 3), 1.5, dtype=np.float32)
    mask = np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8)
    out = mask_depth(depth, mask)
    assert out.tolist() == [[1.5, 0, 0], [0, 0, 1.5]]
    assert (depth == 1.5).all()


def test_mask_depth_scales_a_mask_of_another_size():
    depth = np.ones((4, 4), dtype=np.float32)
    mask = np.zeros((2, 2), dtype=np.uint8)
    mask[0, 0] = 255
    assert mask_depth(depth, mask).sum() == 4
