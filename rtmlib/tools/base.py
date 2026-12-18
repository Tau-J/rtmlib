import os
from abc import ABCMeta, abstractmethod
from typing import Any

import cv2
import numpy as np

from .file import download_checkpoint


def check_mps_support():
    try:
        import onnxruntime
        providers = onnxruntime.get_available_providers()
        return 'MPSExecutionProvider' in providers or 'CoreMLExecutionProvider' in providers
    except ImportError:
        return False


RTMLIB_SETTINGS = {
    'opencv': {
        'cpu': (cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU),

        # You need to manually build OpenCV through cmake
        'cuda': (cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA)
    },
    'onnxruntime': {
        'cpu':
        'CPUExecutionProvider',
        'cuda':
        'CUDAExecutionProvider',
        'rocm':
        'ROCMExecutionProvider',
        'dml':
        'DmlExecutionProvider',
        'mps':
        'CoreMLExecutionProvider'
        if check_mps_support() else 'CPUExecutionProvider'
    },
    'openvino': {
        'cpu': 'CPU',
        'gpu': 'GPU',
        'npu': 'NPU',
    },
}


def _directml_session(ort, model, provider):
    if provider not in ort.get_available_providers():
        raise RuntimeError(
            'DirectML requires an ONNX Runtime build with '
            'DmlExecutionProvider, such as onnxruntime-directml on Windows.')

    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(path_or_bytes=model,
                                   sess_options=options,
                                   providers=[provider])
    if provider not in session.get_providers():
        raise RuntimeError('ONNX Runtime failed to initialize DirectML.')
    # Do not retry the entire model on CPU after a provider failure.
    session.disable_fallback()
    return session


class BaseTool(metaclass=ABCMeta):

    def __init__(self,
                 onnx_model: str = None,
                 model_input_size: tuple = None,
                 mean: tuple = None,
                 std: tuple = None,
                 backend: str = 'opencv',
                 device: str = 'cpu'):

        if not os.path.exists(onnx_model):
            onnx_model = download_checkpoint(onnx_model)

        if backend == 'opencv':
            try:
                providers = RTMLIB_SETTINGS[backend][device]

                session = cv2.dnn.readNetFromONNX(onnx_model)
                session.setPreferableBackend(providers[0])
                session.setPreferableTarget(providers[1])
                self.session = session
            except Exception:
                raise RuntimeError(
                    'This model is not supported by OpenCV'
                    ' backend, please use `pip install'
                    ' onnxruntime` or `pip install'
                    ' onnxruntime-gpu` to install onnxruntime'
                    ' backend. Then specify `backend=onnxruntime`.')  # noqa

        elif backend == 'onnxruntime':
            import onnxruntime as ort

            # 'cuda:device_id'
            if (device not in RTMLIB_SETTINGS[backend]) and ('cuda' in device):
                device_id = int(device.split(':')[-1])
                providers = ('CUDAExecutionProvider', {'device_id': device_id})
            else:
                providers = RTMLIB_SETTINGS[backend][device]

            if device == 'dml':
                self.session = _directml_session(ort, onnx_model, providers)
            else:
                self.session = ort.InferenceSession(path_or_bytes=onnx_model,
                                                    providers=[providers])

        elif backend == 'openvino':
            from openvino import Core
            core = Core()
            model_onnx = core.read_model(model=onnx_model)

            # Map device string to OpenVINO device name
            ov_device = RTMLIB_SETTINGS['openvino'].get(
                device, device.upper())

            self.compiled_model = core.compile_model(
                model=model_onnx,
                device_name=ov_device,
                config={'PERFORMANCE_HINT': 'LATENCY'})
            self.input_layer = self.compiled_model.input(0)
            # Store all output layers (models may have 1, 2, or more)
            self._ov_outputs = [
                self.compiled_model.output(i)
                for i in range(len(model_onnx.outputs))
            ]

        else:
            raise NotImplementedError

        print(f'load {onnx_model} with {backend} backend')

        self.onnx_model = onnx_model
        self.model_input_size = model_input_size
        self.mean = mean
        self.std = std
        self.backend = backend
        self.device = device

    @abstractmethod
    def __call__(self, *args, **kwargs) -> Any:
        """Implement the actual function here."""
        raise NotImplementedError

    def inference(self, img: np.ndarray):
        """Inference model.

        Args:
            img (np.ndarray): Input image in shape.

        Returns:
            outputs (np.ndarray): Output of RTMPose model.
        """
        # build input to (1, 3, H, W)
        img = img.transpose(2, 0, 1)
        img = np.ascontiguousarray(img, dtype=np.float32)
        input = img[None, :, :, :]

        # run model
        if self.backend == 'opencv':
            outNames = self.session.getUnconnectedOutLayersNames()
            self.session.setInput(input)
            outputs = self.session.forward(outNames)
        elif self.backend == 'onnxruntime':
            sess_input = {self.session.get_inputs()[0].name: input}
            sess_output = []
            for out in self.session.get_outputs():
                sess_output.append(out.name)

            outputs = self.session.run(sess_output, sess_input)
        elif self.backend == 'openvino':
            results = self.compiled_model(input)
            outputs = [results[out] for out in self._ov_outputs]

        return outputs
