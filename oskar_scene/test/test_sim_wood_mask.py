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



def test_thick_wood_keeps_branches_by_metric_width():
    from oskar_scene.filters import thick_wood
    wood = np.zeros((100, 100), bool)
    wood[10:90, 10:30] = True   # 20 px wide
    wood[10:90, 60:64] = True   # 4 px wide
    depth = np.full(wood.shape, 1.0, np.float32)
    # fx 1000 px at 1 m: 1 px = 1 mm, so half-widths are ~10 mm and ~2 mm.
    kept = thick_wood(wood, depth, 1000.0, 0.005)
    assert kept[50, 20] and kept[50, 11] and not kept[50, 62]
    # Twice as close, the same pixels are half as thick in metres.
    assert thick_wood(wood, depth, 1000.0, 0.007)[50, 20]
    assert not thick_wood(wood, depth * 0.5, 1000.0, 0.007)[50, 20]
    depth[50:, :] = np.nan
    assert not thick_wood(wood, depth, 1000.0, 0.0)[60, 20]
    half = thick_wood(wood, np.ones_like(depth), 1000.0, 0.005, scale=0.5)
    assert half[50, 20] and not half[50, 62]
