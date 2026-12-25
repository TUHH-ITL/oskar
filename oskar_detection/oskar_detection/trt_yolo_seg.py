"""Ultralytics YOLO-seg as a TensorRT plan, for the Orin (no PyTorch there).

The graph has no NMS: output0 is (1, 4 + classes + 32, anchors) with boxes in
input pixels and sigmoid class scores, output1 the (1, 32, H/4, W/4) mask
prototypes. Each mask is computed only inside its box.
"""

import numpy as np

from oskar_detection.trt_segmenter import TrtEngine, letterbox

PAD = 114


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def decode(out0, protos, content, input_size, shape, threshold, iou=0.7, max_det=300):
    """(masks (N, H, W) bool, scores (N,), boxes (N, 4) x0 y0 x1 y1) in image pixels.

    content is the letterbox's content box (x, y, w, h) in the input; shape the image's (h, w).
    """
    import cv2

    h, w = shape
    p = out0[0].T.astype(np.float32)
    classes = p.shape[1] - 36
    scores = p[:, 4:4 + classes].max(1)
    p, scores = p[scores >= threshold], scores[scores >= threshold]
    empty = (np.zeros((0, h, w), bool), np.zeros(0, np.float32), np.zeros((0, 4)))
    if not len(p):
        return empty
    xywh = np.concatenate([p[:, :2] - p[:, 2:4] / 2, p[:, 2:4]], 1)
    keep = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), threshold, iou),
                      int).reshape(-1)
    keep = keep[np.argsort(-scores[keep])][:max_det]
    if not len(keep):
        return empty
    p, scores = p[keep], scores[keep]
    cx, cy, cw, _ = content
    scale = cw / w  # input pixels per image pixel
    boxes = np.concatenate([p[:, :2] - p[:, 2:4] / 2, p[:, :2] + p[:, 2:4] / 2], 1)
    boxes = (boxes - [cx, cy, cx, cy]) / scale
    boxes = np.clip(boxes, 0, [w, h, w, h])
    protos = protos[0].astype(np.float32)
    stride = input_size[0] / protos.shape[2]
    coefficients = p[:, 4 + classes:]
    masks = np.zeros((len(p), h, w), bool)
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        X0, Y0, X1, Y1 = int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))
        if X1 <= X0 or Y1 <= Y0:
            continue
        # Proto coordinates of the box's pixel centres (bilinear, half-pixel centres).
        u = ((np.arange(X0, X1) + 0.5) * scale + cx) / stride - 0.5
        v = ((np.arange(Y0, Y1) + 0.5) * scale + cy) / stride - 0.5
        px0, py0 = max(int(u[0]) - 1, 0), max(int(v[0]) - 1, 0)
        px1 = min(int(u[-1]) + 3, protos.shape[2])
        py1 = min(int(v[-1]) + 3, protos.shape[1])
        region = protos[:, py0:py1, px0:px1]
        m = _sigmoid(coefficients[k] @ region.reshape(32, -1)).reshape(region.shape[1:])
        map_x, map_y = np.meshgrid((u - px0).astype(np.float32), (v - py0).astype(np.float32))
        masks[k, Y0:Y1, X0:X1] = cv2.remap(m.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_REPLICATE) > 0.5
    return masks, scores, boxes


class TrtYoloSegDetector:
    """detect() like Detector's, from a YOLO-seg TensorRT plan."""

    def __init__(self, spec, confidence_threshold, max_detections=None, nms_iou=0.7):
        self.spec = spec
        self.class_label = spec.class_label
        self.confidence_threshold = confidence_threshold
        self.max_detections = 300 if max_detections is None else int(max_detections)
        self.nms_iou = nms_iou
        self._engine = TrtEngine(spec.engine)
        (self._input,) = self._engine.inputs
        # output0 holds the per-anchor rows, output1 the prototypes (the 4D one).
        self._rows, self._protos = sorted(self._engine.outputs,
                                          key=lambda n: self._engine.outputs[n].ndim)

    def detect(self, image_bgr, confidence_threshold=None):
        import cv2

        threshold = self.confidence_threshold if confidence_threshold is None \
            else confidence_threshold
        padded, content = letterbox(image_bgr, self.spec.input_size, PAD, cv2.INTER_LINEAR)
        buffer = self._engine.inputs[self._input]
        np.multiply(padded.transpose(2, 0, 1)[::-1], 1.0 / 255.0, out=buffer[0],
                    casting="unsafe")
        out = self._engine.run()
        return decode(out[self._rows], out[self._protos], content, self.spec.input_size,
                      image_bgr.shape[:2], threshold, self.nms_iou, self.max_detections)
