import cv2
import numpy as np

from oskar_online_perception.detection_3d_node import mask_window


def _eroded_pixels(mask, rows, cols, kernel):
    r, c = np.nonzero(cv2.erode(mask[rows, cols], kernel))
    return sorted(zip(r + rows.start, c + cols.start))


def test_eroding_inside_the_window_matches_the_full_frame():
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = np.zeros((60, 80), np.uint8)
    mask[10:30, 20:45] = 1   # fills its box to the edge
    mask[0:8, 70:80] = 1     # touches the frame corner
    for box in ([20, 10, 45, 30], [70, 0, 80, 8]):
        part = np.zeros_like(mask)
        x0, y0, x1, y1 = box
        part[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        rows, cols = mask_window(part, np.array(box, float), 3)
        full = sorted(zip(*np.nonzero(cv2.erode(part, kernel))))
        assert _eroded_pixels(part, rows, cols, kernel) == full


def test_a_mask_without_a_box_uses_its_own_extent():
    mask = np.zeros((20, 20), bool)
    mask[5:9, 3:6] = True
    assert mask_window(mask, np.zeros(4), 1) == (slice(4, 10), slice(2, 7))
    assert mask_window(np.zeros((5, 5), bool), np.zeros(4), 1) == (slice(0, 0), slice(0, 0))
