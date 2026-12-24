import numpy as np

from oskar_detection import load_segmenter_spec
from oskar_detection.trt_segmenter import letterbox, unletterbox


def test_letterbox_round_trip_puts_labels_back_on_their_pixels():
    image = np.zeros((1080, 1920, 3), np.uint8)
    image[500:580, 900:1020] = 255
    padded, box = letterbox(image, (1280, 800))
    assert padded.shape == (800, 1280, 3) and box == (0, 40, 1280, 720)
    # The engine's label map is at 1.5x its input, like the 1920x1200 output.
    labels = np.kron((padded[:, :, 0] > 127).astype(np.uint8), np.ones((3, 3), np.uint8))
    labels = labels[::2, ::2]
    back = unletterbox(labels, (1280, 800), box, image.shape[:2])
    assert back.shape == (1080, 1920)
    truth = image[:, :, 0] > 127
    assert (back.astype(bool) == truth).mean() > 0.999


def test_orin_obstacle_model_file_names_its_engine_and_obstacle_classes():
    spec = load_segmenter_spec("obstacle_segformer_orin")
    assert spec.engine.name.endswith(".plan") and spec.classes == (1, 2, 3)
    assert spec.weights is None
