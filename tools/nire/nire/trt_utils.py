"""TensorRT helpers (Python). Needs the `tensorrt` package matching your TensorRT install, and PyTorch with CUDA."""

from __future__ import annotations

import json
from pathlib import Path


def require_tensorrt():
    try:
        import tensorrt as trt
    except ImportError as e:
        raise SystemExit(
            "TensorRT Python package not found. Install the wheel that matches the TensorRT SDK "
            "DirectView is built with (see docs/NIRE.md), e.g. pip install tensorrt-cu13==<version>."
        ) from e
    return trt


def write_sidecar(engine: Path, onnx: Path, extra: dict | None = None) -> None:
    """Same format the C++ side reads (src/experimental/trt/TrtEngine.cpp)."""
    import tensorrt as trt
    import torch

    major, minor, patch = (int(p) for p in trt.__version__.split(".")[:3])
    cc = torch.cuda.get_device_capability()
    meta = {
        "tensorrt_major": major, "tensorrt_minor": minor, "tensorrt_patch": patch,
        "compute_major": cc[0], "compute_minor": cc[1],
        "gpu_name": torch.cuda.get_device_name(), "source": str(onnx),
    }
    meta.update(extra or {})
    Path(str(engine) + ".json").write_text(json.dumps(meta, indent=2))


class TrtRunner:
    """Runs a serialized engine on torch CUDA tensors (no host copies)."""

    def __init__(self, engine_path: str | Path):
        trt = require_tensorrt()
        import torch

        self.torch = torch
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        data = Path(engine_path).read_bytes()
        self.engine = self.runtime.deserialize_cuda_engine(data)
        if self.engine is None:
            raise RuntimeError(f"could not load {engine_path}; it was probably built with another TensorRT version or GPU")
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        to_torch = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        self.dtypes = {n: to_torch[self.engine.get_tensor_dtype(n)] for n in names}
        self._out_cache: dict = {}

    def __call__(self, x):
        torch = self.torch
        name_in, name_out = self.inputs[0], self.outputs[0]
        x = x.to(device="cuda", dtype=self.dtypes[name_in]).contiguous()
        self.context.set_input_shape(name_in, tuple(x.shape))
        shape = tuple(self.context.get_tensor_shape(name_out))
        out = self._out_cache.get(shape)
        if out is None:
            out = torch.empty(shape, device="cuda", dtype=self.dtypes[name_out])
            self._out_cache = {shape: out}
        self.context.set_tensor_address(name_in, x.data_ptr())
        self.context.set_tensor_address(name_out, out.data_ptr())
        stream = torch.cuda.current_stream().cuda_stream
        if not self.context.execute_async_v3(stream):
            raise RuntimeError("TensorRT execution failed")
        return out
