#!/usr/bin/env python3
"""Print the NIRE tool stack on this PC and flag known incompatibilities. Run this before installing more."""

from __future__ import annotations

import importlib
import platform
import sys


def version(mod: str) -> str | None:
    try:
        return getattr(importlib.import_module(mod), "__version__", "installed")
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    problems = []
    print(f"Python      {platform.python_version()} ({platform.system()} {platform.machine()})")
    if sys.version_info < (3, 10):
        problems.append("Python 3.10 or newer is required")
    torch_v = version("torch")
    print(f"PyTorch     {torch_v or 'missing'}")
    if torch_v:
        import torch

        print(f"  CUDA build {torch.version.cuda or 'none (CPU-only build)'}; cuDNN {torch.backends.cudnn.version()}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                cc = torch.cuda.get_device_capability(i)
                free, total = torch.cuda.mem_get_info(i)
                print(f"  GPU {i}     {torch.cuda.get_device_name(i)}  sm_{cc[0]}{cc[1]}  "
                      f"{free / 2**30:.1f}/{total / 2**30:.1f} GB free")
                if cc < (7, 5):
                    problems.append(f"GPU {i} is older than Turing; TensorRT 11 does not support it")
                elif cc[0] == 7:
                    print("            Turing: FP16 is the target; no BF16, so training uses FP16 autocast")
        else:
            problems.append("PyTorch cannot see a CUDA GPU (CPU-only build or driver problem); training will be very slow")
    else:
        problems.append("install PyTorch with CUDA from pytorch.org")
    for mod in ("numpy", "PIL", "yaml", "onnx", "onnxscript", "onnxruntime", "tensorrt", "torchvision"):
        print(f"{mod:<12}{version(mod) or 'missing'}")
    trt_v = version("tensorrt")
    if trt_v and not trt_v.startswith("11."):
        problems.append(f"TensorRT {trt_v}: these tools target TensorRT 11 (strongly typed). Engines must be built with "
                        "the same TensorRT version DirectView was compiled against")
    for m in ("onnx", "onnxruntime", "yaml"):
        if not version(m):
            problems.append(f"missing {m} (pip install -r requirements.txt)")
    print()
    for p in problems:
        print(f"PROBLEM: {p}")
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
