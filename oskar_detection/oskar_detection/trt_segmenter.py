"""TensorRT label-map segmenter, for the Orin (no PyTorch there).

CUDA memory goes through libcudart by ctypes, so the only Python needs are
tensorrt and numpy.
"""

import ctypes
import ctypes.util
from pathlib import Path

import numpy as np

H2D, D2H = 1, 2


def letterbox(image, size, pad=0, interpolation=None):
    """Scale image to fit size (w, h) and pad it; returns it and the content box (x, y, w, h)."""
    import cv2

    h, w = image.shape[:2]
    scale = min(size[0] / w, size[1] / h)
    cw, ch = round(w * scale), round(h * scale)
    x, y = (size[0] - cw) // 2, (size[1] - ch) // 2
    out = np.full((size[1], size[0], 3), pad, image.dtype)
    out[y:y + ch, x:x + cw] = image if (cw, ch) == (w, h) else cv2.resize(
        image, (cw, ch), interpolation=cv2.INTER_AREA if interpolation is None else interpolation)
    return out, (x, y, cw, ch)


def unletterbox(labels, input_size, box, shape):
    """The label map's part over the content box, at the original image shape (h, w)."""
    import cv2

    fx, fy = labels.shape[1] / input_size[0], labels.shape[0] / input_size[1]
    x, y, w, h = box
    crop = labels[round(y * fy):round((y + h) * fy), round(x * fx):round((x + w) * fx)]
    return cv2.resize(crop, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def _cudart():
    for name in (ctypes.util.find_library("cudart"), "libcudart.so",
                 "/usr/local/cuda/lib64/libcudart.so"):
        if name:
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
    raise OSError("libcudart not found")


class TrtEngine:
    """A TensorRT plan with one host and one device buffer per IO tensor."""

    def __init__(self, path):
        import tensorrt as trt

        self._cuda = _cudart()
        logger = trt.Logger(trt.Logger.WARNING)
        self._engine = trt.Runtime(logger).deserialize_cuda_engine(Path(path).read_bytes())
        if self._engine is None:
            raise RuntimeError(f"cannot load TensorRT engine {path}")
        self._context = self._engine.create_execution_context()
        self._stream = ctypes.c_void_p()
        self._check(self._cuda.cudaStreamCreate(ctypes.byref(self._stream)))
        self.inputs, self.outputs, self._device = {}, {}, {}
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            shape = tuple(self._engine.get_tensor_shape(name))
            dtype = np.dtype(trt.nptype(self._engine.get_tensor_dtype(name)))
            host = np.empty(shape, dtype)
            pointer = ctypes.c_void_p()
            self._check(self._cuda.cudaMalloc(ctypes.byref(pointer), ctypes.c_size_t(host.nbytes)))
            self._context.set_tensor_address(name, pointer.value)
            self._device[name] = pointer
            is_input = self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            (self.inputs if is_input else self.outputs)[name] = host

    @staticmethod
    def _check(code):
        if code != 0:
            raise RuntimeError(f"CUDA error {code}")

    def _copy(self, dst, src, nbytes, kind):
        self._check(self._cuda.cudaMemcpyAsync(dst, src, ctypes.c_size_t(nbytes),
                                               ctypes.c_int(kind), self._stream))

    def run(self):
        """Runs on what is in the input buffers; the output buffers hold the result."""
        for name, host in self.inputs.items():
            self._copy(self._device[name], host.ctypes.data_as(ctypes.c_void_p), host.nbytes, H2D)
        if not self._context.execute_async_v3(self._stream.value):
            raise RuntimeError("TensorRT inference failed")
        for name, host in self.outputs.items():
            self._copy(host.ctypes.data_as(ctypes.c_void_p), self._device[name], host.nbytes, D2H)
        self._check(self._cuda.cudaStreamSynchronize(self._stream))
        return self.outputs


class TrtLabelSegmenter:
    def __init__(self, spec):
        self.spec = spec
        self.class_label = spec.class_label
        self._engine = TrtEngine(spec.engine)
        (self._input,), (self._output,) = self._engine.inputs, self._engine.outputs

    def labels(self, image_bgr):
        """The engine's label map, at the image's size."""
        import cv2

        # Stretched, not letterboxed, as in training; padding cost 0.04-0.14 wire IoU at 960x608.
        size = tuple(self.spec.input_size)
        resized = cv2.resize(image_bgr, size, interpolation=cv2.INTER_AREA)
        box = (0, 0, *size)
        x = (cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
             - self.spec.mean) / self.spec.std
        self._engine.inputs[self._input][...] = x.transpose(2, 0, 1)[None]
        out = self._engine.run()[self._output]
        return unletterbox(out.reshape(out.shape[-2:]), self.spec.input_size, box,
                           image_bgr.shape[:2])

    def segment(self, image_bgr):
        return np.isin(self.labels(image_bgr), self.spec.classes).astype(np.float32)
