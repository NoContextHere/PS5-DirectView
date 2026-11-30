"""Check tools/rife/ifnet.py against vs-rife's own IFNet modules.

    git clone --depth 1 https://github.com/HolyWu/vs-rife
    python test_vsrife_parity.py --vsrife vs-rife [--weights <dir with flownet_v4.*.pkl>]

For every RIFE version in ifnet.ARCHS this builds vs-rife's network
(vsrife/IFNet_HDv3_v4_*.py, imported without VapourSynth), gives both the
same weights, runs both on the same padded frames at two sizes and requires
the interpolated frames to match (FP32, max abs difference < 1e-5).

The comparison uses upstream's linspace sampling grid. The exported graph
builds the same grid from cumulative sums (so H and W stay dynamic in ONNX);
that differs from linspace by ~1e-7, which test_export.py checks separately.

Without --weights the weights are random (proves the layouts and the forward
pass are the same). With --weights, every flownet_v<version>.pkl found there
is loaded through ifnet.load_ifnet (strict, as export_onnx.py does) and
through vs-rife's loader, so the official files are checked too.
"""

import argparse
import importlib
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ifnet  # noqa: E402
from ifnet import ARCHS, IFNet, RifeInterpolator, load_ifnet, pad_multiple, weights_name  # noqa: E402


def vsrife_module(root, version):
    """Import vsrife/IFNet_HDv3_v4_<n>.py without running vsrife/__init__.py
    (which needs VapourSynth)."""
    pkg_dir = os.path.join(root, "vsrife")
    if "vsrife" not in sys.modules:
        pkg = types.ModuleType("vsrife")
        pkg.__path__ = [pkg_dir]
        sys.modules["vsrife"] = pkg
    name = "IFNet_HDv3_v" + version.replace(".", "_").replace("-", "_")
    return importlib.import_module(f"vsrife.{name}")


def vsrife_forward(mod, state, version, img0, img1, t):
    net = mod.IFNet(1.0, False).eval()
    net.load_state_dict(state, strict=False)
    missing = set(net.state_dict()) - set(state)
    assert not missing, f"{version}: vs-rife expects weights ifnet.py does not have: {sorted(missing)[:4]}"
    _, _, h, w = img0.shape
    div = torch.tensor([(w - 1.0) / 2.0, (h - 1.0) / 2.0])
    hor = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(-1, -1, h, -1)
    ver = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(-1, -1, -1, w)
    grid = torch.cat([hor, ver], 1)
    ts = torch.full((1, 1, h, w), t)
    if ARCHS[version]["head"]:
        enc = mod.Head().eval()
        enc.load_state_dict({k[len("encode."):]: v for k, v in state.items() if k.startswith("encode.")})
        return net(img0, img1, ts, div, grid, enc(img0), enc(img1))
    return net(img0, img1, ts, div, grid)


def _linspace_grid(zero):
    _, _, h, w = zero.shape
    hor = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(-1, -1, h, -1)
    ver = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(-1, -1, -1, w)
    return torch.cat([hor, ver], 1), torch.tensor((w - 1) / 2.0), torch.tensor((h - 1) / 2.0)


def check(root, version, state, sizes=((2, 3), (3, 2))):
    mod = vsrife_module(root, version)
    ours = IFNet(version).eval()
    ours.load_state_dict(state, strict=True)
    m = pad_multiple(version, 1.0)
    worst = 0.0
    for hm, wm in sizes:
        torch.manual_seed(hm * 7 + wm)
        img0 = torch.rand(1, 3, hm * m, wm * m)
        img1 = (img0 + 0.1 * torch.randn_like(img0)).roll(3, 3).clamp(0, 1)
        dynamic_grid = ifnet._grid_like
        ifnet._grid_like = _linspace_grid
        try:
            with torch.no_grad():
                ref = vsrife_forward(mod, state, version, img0, img1, 0.5)
                got = RifeInterpolator(ours)(img0, img1, torch.full((1, 1, 1, 1), 0.5))
        finally:
            ifnet._grid_like = dynamic_grid
        worst = max(worst, (ref - got).abs().max().item())
    return worst


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vsrife", required=True, help="vs-rife checkout (folder that holds vsrife/)")
    p.add_argument("--weights", help="folder with official flownet_v<version>.pkl files (optional)")
    a = p.parse_args(argv)
    failed = 0
    for version in ARCHS:
        torch.manual_seed(1)
        state = IFNet(version).state_dict()
        state = {k: torch.randn_like(v) * 0.05 if v.dim() > 1 else v + 0.01 * torch.randn_like(v)
                 for k, v in state.items()}
        diff = check(a.vsrife, version, state)
        line = f"{version:<11} random weights: max diff {diff:.2e}"
        ok = diff < 1e-5
        if a.weights:
            path = os.path.join(a.weights, weights_name(version))
            if os.path.exists(path):
                real = load_ifnet(path, version).state_dict()
                d2 = check(a.vsrife, version, real)
                line += f" | {weights_name(version)}: max diff {d2:.2e}"
                ok = ok and d2 < 1e-5
            else:
                line += " | official weights not in --weights"
        print(("ok   " if ok else "FAIL ") + line)
        failed += not ok
    if failed:
        print(f"{failed} version(s) differ from vs-rife")
        return 1
    print("ifnet.py matches vs-rife for every version")
    return 0


if __name__ == "__main__":
    sys.exit(main())
