import numpy as np

from oskar_detection.trt_yolo_seg import decode


def _rows(anchors):
    """output0 (1, 37, N) from (cx, cy, w, h, score, coefficients) per anchor."""
    out = np.zeros((1, 37, len(anchors)), np.float32)
    for i, (cx, cy, w, h, score, coef) in enumerate(anchors):
        out[0, :5, i] = cx, cy, w, h, score
        out[0, 5:, i] = coef
    return out


def test_decode_keeps_the_best_of_overlapping_boxes_and_masks_only_inside_its_box():
    # Input 64x48 holding a 64x40 image letterboxed 4 px down; prototypes at stride 4.
    protos = np.zeros((1, 32, 12, 16), np.float32)
    protos[0, 0] = 10.0  # channel 0 is "on" everywhere
    on = np.zeros(32)
    on[0] = 1.0
    out0 = _rows([
        (20, 20, 16, 16, 0.9, on),   # box x 12..28, y 12..28 in the input
        (21, 20, 16, 16, 0.8, on),   # overlaps the first: suppressed
        (50, 30, 8, 8, 0.7, -on),    # its own box, mask off
        (50, 10, 8, 8, 0.1, on),     # below the threshold
    ])
    masks, scores, boxes = decode(out0, protos, (0, 4, 64, 40), (64, 48), (40, 64), 0.25)
    assert np.allclose(scores, [0.9, 0.7])
    assert boxes[0].tolist() == [12, 8, 28, 24]
    assert masks.shape == (2, 40, 64)
    assert masks[0].sum() == 16 * 16 and masks[0, 8:24, 12:28].all()
    assert not masks[1].any()


def test_decode_of_nothing_above_the_threshold_is_empty():
    out0 = _rows([(20, 20, 16, 16, 0.1, np.zeros(32))])
    masks, scores, boxes = decode(out0, np.zeros((1, 32, 12, 16), np.float32), (0, 0, 64, 48),
                                  (64, 48), (48, 64), 0.25)
    assert masks.shape == (0, 48, 64) and not len(scores) and boxes.shape == (0, 4)
