"""TensorRT label-map segmenter, for the Orin (no PyTorch there).

CUDA memory goes through libcudart by ctypes, so the only Python needs are
tensorrt and numpy.
"""

import ctypes
import ctypes.util

import numpy as np

H2D, D2H = 1, 2


def letterbox(image, size):
    """Scale image to fit size (w, h) and pad it; returns it and the content box (x, y, w, h)."""
    import cv2

    h, w = image.shape[:2]
    scale = min(size[0] / w, size[1] / h)
    cw, ch = round(w * scale), round(h * scale)
    x, y = (size[0] - cw) // 2, (size[1] - ch) // 2
    out = np.zeros((size[1], size[0], 3), image.dtype)
    out[y:y + ch, x:x + cw] = cv2.resize(image, (cw, ch), interpolation=cv2.INTER_AREA)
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


class TrtLabelSegmenter:
    def __init__(self, spec):
        import tensorrt as trt

        self.spec = spec
        self.class_label = spec.class_label
        self._cuda = _cudart()
        logger = trt.Logger(trt.Logger.WARNING)
        self._engine = trt.Runtime(logger).deserialize_cuda_engine(spec.engine.read_bytes())
        if self._engine is None:
            raise RuntimeError(f"cannot load TensorRT engine {spec.engine}")
        self._context = self._engine.create_execution_context()
        self._stream = ctypes.c_void_p()
        self._check(self._cuda.cudaStreamCreate(ctypes.byref(self._stream)))
        self._host, self._device = {}, {}
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            shape = tuple(self._engine.get_tensor_shape(name))
            dtype = np.dtype(trt.nptype(self._engine.get_tensor_dtype(name)))
            host = np.empty(shape, dtype)
            pointer = ctypes.c_void_p()
            self._check(self._cuda.cudaMalloc(ctypes.byref(pointer), ctypes.c_size_t(host.nbytes)))
            self._context.set_tensor_address(name, pointer.value)
            self._host[name], self._device[name] = host, pointer
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self._input = name
            else:
                self._output = name

    @staticmethod
    def _check(code):
        if code != 0:
            raise RuntimeError(f"CUDA error {code}")

    def _copy(self, dst, src, nbytes, kind):
        self._check(self._cuda.cudaMemcpyAsync(dst, src, ctypes.c_size_t(nbytes),
                                               ctypes.c_int(kind), self._stream))

    def labels(self, image_bgr):
        """The engine's label map, at the image's size."""
        import cv2

        padded, box = letterbox(image_bgr, self.spec.input_size)
        x = (cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
             - self.spec.mean) / self.spec.std
        host_in, host_out = self._host[self._input], self._host[self._output]
        host_in[...] = x.transpose(2, 0, 1)[None]
        self._copy(self._device[self._input], host_in.ctypes.data_as(ctypes.c_void_p),
                   host_in.nbytes, H2D)
        if not self._context.execute_async_v3(self._stream.value):
            raise RuntimeError("TensorRT inference failed")
        self._copy(host_out.ctypes.data_as(ctypes.c_void_p), self._device[self._output],
                   host_out.nbytes, D2H)
        self._check(self._cuda.cudaStreamSynchronize(self._stream))
        return unletterbox(host_out.reshape(host_out.shape[-2:]), self.spec.input_size, box,
                           image_bgr.shape[:2])

    def segment(self, image_bgr):
        return np.isin(self.labels(image_bgr), self.spec.classes).astype(np.float32)
