#!/usr/bin/env python3
"""Build a TensorRT engine from a NIRE ONNX export, on the GPU that will run it.

    python build_engine.py --onnx exports/gta6.onnx --engine exports/gta6_2070s.engine --input-size 2560x1440
    python build_engine.py --onnx ... --engine ... --tile 512             # engine for tiled inference

Engines are tied to the TensorRT version and GPU architecture. A .json
sidecar records both so DirectView can explain a mismatch. DirectView can also
build the engine itself when you select the .onnx file in the Experimental tab.

Precision comes from the ONNX file (TensorRT 11 is strongly typed): export with
--precision fp16 for an FP16 engine.

Equivalent trtexec command (printed for reference):
    trtexec --onnx=X.onnx --saveEngine=X.engine --shapes=input:1x3x1440x2560 --timingCacheFile=X.cache
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nire.trt_utils import require_tensorrt, write_sidecar  # noqa: E402


def parse_size(s: str) -> tuple[int, int]:
    w, _, h = s.lower().partition("x")
    return int(w), int(h)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--engine", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--input-size", type=parse_size, help="WxH of the capture (full-frame engine)")
    g.add_argument("--tile", type=int, help="square tile size in input pixels (tiled engine)")
    ap.add_argument("--max-size", type=parse_size, default=None,
                    help="also accept inputs up to WxH (dynamic profile; opt = --input-size)")
    ap.add_argument("--workspace-mb", type=int, default=1024)
    ap.add_argument("--opt-level", type=int, default=3, help="builder optimisation level 0-5")
    args = ap.parse_args()

    trt = require_tensorrt()
    onnx, engine = Path(args.onnx), Path(args.engine)
    print(f"TensorRT {trt.__version__}")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # TensorRT 11: always strongly typed
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx)):
        for i in range(parser.num_errors):
            print(parser.get_error(i), file=sys.stderr)
        return 1

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_mb << 20)
    config.builder_optimization_level = args.opt_level

    w, h = args.input_size if args.input_size else (args.tile, args.tile)
    opt = (1, 3, h, w)
    inp = network.get_input(0)
    if any(d < 0 for d in inp.shape):
        mw, mh = args.max_size or (w, h)
        profile = builder.create_optimization_profile()
        profile.set_shape(inp.name, opt, opt, (1, 3, mh, mw))
        config.add_optimization_profile(profile)
    print(f"input {inp.name} {tuple(inp.shape)} dtype {inp.dtype}; building for {opt}")

    cache_path = Path(str(engine) + ".timing.cache")
    cache = config.create_timing_cache(cache_path.read_bytes() if cache_path.exists() else b"")
    config.set_timing_cache(cache, ignore_mismatch=False)

    t0 = time.time()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        print("error: engine build failed (see TensorRT messages above)", file=sys.stderr)
        return 1
    engine.parent.mkdir(parents=True, exist_ok=True)
    engine.write_bytes(bytes(plan))
    cache_path.write_bytes(bytes(config.get_timing_cache().serialize()))
    meta_json = onnx.with_suffix(".nire.json")
    extra = {"input_width": w, "input_height": h, "tiled": bool(args.tile)}
    if meta_json.exists():
        m = json.loads(meta_json.read_text())
        extra.update({"unshuffle": m["model_config"]["unshuffle"], "shuffle": m["model_config"]["shuffle"],
                      "receptive_radius": m["receptive_radius"], "trained": m["trained"]})
    write_sidecar(engine, onnx, extra)
    print(f"wrote {engine} ({engine.stat().st_size / 2**20:.1f} MB) in {time.time() - t0:.0f} s")
    print(f"equivalent: trtexec --onnx={onnx} --saveEngine={engine} --shapes={inp.name}:1x3x{h}x{w} "
          f"--timingCacheFile={cache_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
