import numpy as np

from oskar_scene.sim_wood_mask_node import fold_ids, wood_ids


def test_wood_ids_skip_background_and_match_patterns():
    labels = {"0": "BACKGROUND", "1": "UNLABELLED",
              "5": "/World/Orchard/AppleTree_00/tree_trunk",
              "6": "/World/Orchard/AppleTree_00/tree_branches_thick",
              "7": "/World/Orchard/AppleTree_00/tree_twigs",
              "8": "/World/Orchard/AppleTree_00/Flower_C00_K_0",
              "time_stamp": {"sec": 1}}
    assert wood_ids(labels, ["tree_trunk", "tree_branches_thick"]) == {5, 6}


def test_fold_ids_keeps_colours_distinct():
    raw = np.array([[[0, 0, 1, 0], [0, 1, 0, 0]]], dtype=np.uint8)
    flat = fold_ids(raw)
    assert flat.shape == (1, 2) and flat[0, 0] != flat[0, 1]
    assert fold_ids(np.array([[3, 4]], dtype=np.uint32)).tolist() == [[3, 4]]
