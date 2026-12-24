"""Load and run a per-pixel (semantic) segmentation model described by a model file.

    class_label: wood
    architecture: segformer
    weights: ~/.../wood_segformer/weights     # transformers save_pretrained dir
    input_size: [960, 600]                     # width, height fed to the model
    normalize: {mean: [...], std: [...]}       # on RGB in [0, 1]

segment(image_bgr) returns an HxW float32 probability of class_label, at the
input's size. The threshold, like the detectors' confidence, is the caller's.

A file with `engine:` (a TensorRT plan whose output is a label map, argmax
inside the graph) runs that instead, for the Orin; `classes:` lists the labels
that count as class_label, and segment() returns 1.0 there, else 0.0. The frame
is letterboxed into input_size, so the camera's aspect ratio may differ.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from oskar_detection.detector import resolve_model

SEGMENTER_ARCHITECTURES = ("segformer",)


@dataclass
class SegmenterSpec:
    class_label: str
    architecture: str
    weights: Path
    input_size: tuple
    mean: np.ndarray
    std: np.ndarray
    engine: Path = None
    classes: tuple = (1,)


def load_segmenter_spec(name_or_path):
    path = resolve_model(name_or_path)
    data = yaml.safe_load(path.read_text())
    architecture = str(data["architecture"]).lower()
    if architecture not in SEGMENTER_ARCHITECTURES:
        raise ValueError(f"{path}: architecture must be one of {SEGMENTER_ARCHITECTURES}")
    def local(key):
        if key not in data:
            return None
        value = Path(data[key]).expanduser()
        return value if value.is_absolute() else path.parent / value

    norm = data["normalize"]
    return SegmenterSpec(str(data["class_label"]), architecture, local("weights"),
                         tuple(int(v) for v in data["input_size"]),
                         np.array(norm["mean"], np.float32), np.array(norm["std"], np.float32),
                         local("engine"), tuple(int(v) for v in data.get("classes", (1,))))


class Segmenter:
    def __init__(self, spec, model, device):
        self.spec = spec
        self.class_label = spec.class_label
        self._model = model
        self._device = device

    def segment(self, image_bgr):
        import cv2
        import torch

        h, w = image_bgr.shape[:2]
        x = cv2.resize(image_bgr, self.spec.input_size, interpolation=cv2.INTER_AREA)
        x = (cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
             - self.spec.mean) / self.spec.std
        x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(self._device)
        with torch.no_grad():
            logits = self._model(pixel_values=x).logits
            prob = torch.nn.functional.interpolate(
                logits.float(), size=(h, w), mode="bilinear").softmax(1)[0, 1]
        return prob.cpu().numpy().astype(np.float32)


def load_segmenter(name_or_path, device="cuda"):
    """Load the segmentation model a model file describes."""
    spec = load_segmenter_spec(name_or_path)
    if spec.engine is not None:
        from oskar_detection.trt_segmenter import TrtLabelSegmenter

        return TrtLabelSegmenter(spec)
    import torch
    from transformers import SegformerForSemanticSegmentation

    if spec.weights is None or not spec.weights.is_dir():
        raise FileNotFoundError(f"weights directory does not exist: {spec.weights}")
    device = device if torch.cuda.is_available() else "cpu"
    model = SegformerForSemanticSegmentation.from_pretrained(spec.weights).to(device).eval()
    return Segmenter(spec, model, device)
