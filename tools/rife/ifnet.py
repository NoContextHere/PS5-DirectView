# RIFE 4.x IFNet architectures (4.6, 4.13 to 4.26, lite and heavy), used only
# to export the model to ONNX.
#
# Adapted from vs-rife 5.7.0 (vsrife/IFNet_HDv3_v4_*.py and warplayer.py),
# Copyright (c) 2021 HolyWu, MIT License, which is itself based on
# Practical-RIFE, Copyright (c) 2021 hzwer, MIT License.
# See third_party/rife/LICENSE for both notices.
#
# Three layouts ("families") cover every supported version. All refine the
# flow coarse to fine with 4 or 5 IFBlocks and differ only in widths, encoder
# channels and the downscale of each block, so one class driven by the ARCHS
# table builds all of them:
#   4.6   no encoder; each block adds to the mask (mask = mask + m).
#   4.13  a small conv "Head" encoder (4.13-4.20, 4.24, and the 4.15-4.17
#         lites); each block replaces the mask.
#   4.22  Head encoder, and each block also hands 8 feature channels to the
#         next one (4.21-4.23, 4.25, 4.26 and their lite/heavy versions).
# Parameter names are unchanged from upstream, so the official
# flownet_v<version>.pkl files load without remapping. test_vsrife_parity.py
# checks every version against vs-rife's own modules.
#
# Changes from upstream for DirectView:
#   * The sampling grid and flow normaliser are computed inside the graph from
#     the input size, so one ONNX file works at any capture size.
#   * RifeInterpolator wraps IFNet so the exported graph takes two RGB frames
#     and a timestep and returns the frame in between. The encoder features
#     are computed inside the graph.

import torch
import torch.nn as nn
import torch.nn.functional as F

# family: layout (see the top of this file), head: Head hidden width (0 = no
# encoder), enc: encoder output channels per frame, blocks: IFBlock widths
# (coarse to fine), scales: downscale of each block at flow scale 1.0,
# modulo: input size multiple at flow scale 1.0 (vs-rife).
_V413 = dict(family="4.13", head=32, enc=8, blocks=(192, 128, 96, 64), scales=(8, 4, 2, 1), modulo=32)
_V413_LITE = dict(family="4.13", head=16, enc=4, blocks=(128, 96, 64, 48), scales=(8, 4, 2, 1), modulo=32)
_V421 = dict(family="4.22", head=32, enc=8, blocks=(256, 192, 96, 48), scales=(8, 4, 2, 1), modulo=32)
ARCHS = {
    "4.6":        dict(family="4.6", head=0, enc=0, blocks=(192, 128, 96, 64), scales=(8, 4, 2, 1), modulo=32,
                       name="RIFE 4.6"),
    "4.13":       dict(_V413, name="RIFE 4.13"),
    "4.14":       dict(_V413, name="RIFE 4.14"),
    "4.15":       dict(_V413, name="RIFE 4.15"),
    "4.15-lite":  dict(_V413_LITE, name="RIFE 4.15 Lite"),
    "4.16-lite":  dict(_V413_LITE, name="RIFE 4.16 Lite"),
    "4.17":       dict(_V413, name="RIFE 4.17"),
    "4.17-lite":  dict(_V413_LITE, name="RIFE 4.17 Lite"),
    "4.18":       dict(_V413, name="RIFE 4.18"),
    "4.19":       dict(_V413, name="RIFE 4.19"),
    "4.20":       dict(family="4.13", head=32, enc=8, blocks=(384, 192, 96, 48), scales=(8, 4, 2, 1), modulo=32,
                       name="RIFE 4.20"),
    "4.21":       dict(_V421, name="RIFE 4.21"),
    "4.22":       dict(_V421, name="RIFE 4.22"),
    "4.22-lite":  dict(family="4.22", head=16, enc=4, blocks=(192, 128, 64, 32), scales=(8, 4, 2, 1), modulo=32,
                       name="RIFE 4.22 Lite"),
    "4.23":       dict(_V421, name="RIFE 4.23"),
    "4.24":       dict(_V413, name="RIFE 4.24"),
    "4.25":       dict(family="4.22", head=16, enc=4, blocks=(192, 128, 96, 64, 32), scales=(16, 8, 4, 2, 1),
                       modulo=64, name="RIFE 4.25"),
    "4.25-lite":  dict(family="4.22", head=16, enc=4, blocks=(192, 128, 96, 64, 24), scales=(32, 16, 8, 4, 1),
                       modulo=128, name="RIFE 4.25 Lite"),
    "4.25-heavy": dict(family="4.22", head=16, enc=4, blocks=(384, 256, 192, 128, 64), scales=(16, 8, 4, 2, 1),
                       modulo=64, name="RIFE 4.25 Heavy"),
    "4.26":       dict(family="4.22", head=16, enc=4, blocks=(192, 128, 96, 64, 32), scales=(16, 8, 4, 2, 1),
                       modulo=64, name="RIFE 4.26"),
    "4.26-heavy": dict(family="4.22", head=16, enc=16, blocks=(192, 128, 96, 64, 32), scales=(16, 8, 4, 2, 1),
                       modulo=64, name="RIFE 4.26 Heavy"),
}


def canonical_version(v: str) -> str:
    """'4.25.lite', 'v4.25-lite', 'rife-v4.25-lite' -> '4.25-lite'."""
    s = v.strip().lower()
    for prefix in ("rife-", "rife_", "rife"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    s = s.lstrip("v")
    for suffix in ("lite", "heavy"):
        s = s.replace("." + suffix, "-" + suffix).replace("_" + suffix, "-" + suffix)
    if s not in ARCHS:
        raise ValueError(f"unknown RIFE version '{v}'. Supported: {', '.join(ARCHS)}")
    return s


def model_id(version: str) -> str:
    """Id written to the sidecar and checked by DirectView, e.g. 'rife-v4.25-lite'."""
    return "rife-v" + canonical_version(version)


def weights_name(version: str) -> str:
    """File name used by vs-rife's model mirror, e.g. 'flownet_v4.25.lite.pkl'."""
    return "flownet_v" + canonical_version(version).replace("-", ".") + ".pkl"


def pad_multiple(version: str, scale: float) -> int:
    """Input height/width must be a multiple of this (vs-rife: max(modulo, modulo / scale))."""
    m = ARCHS[canonical_version(version)]["modulo"]
    return max(m, int(m / scale))


def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                  padding=padding, dilation=dilation, bias=True),
        nn.LeakyReLU(0.2, True),
    )


class Head(nn.Module):
    def __init__(self, hidden=16, out=4):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, hidden, 3, 2, 1)
        self.cnn1 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.cnn2 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(hidden, out, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        x = x.clamp(0.0, 1.0)
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class ResConv(nn.Module):
    def __init__(self, c, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, in_planes, c=64, out=13):
        super().__init__()
        self.conv0 = nn.Sequential(conv(in_planes, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
        # out = 4 flow + 1 mask (+ 8 features in the 4.22 family).
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * out, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x, flow=None, scale=1.0):
        x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear")
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear") / scale
            x = torch.cat((x, flow), 1)
        feat = self.conv0(x)
        feat = self.convblock(feat)
        tmp = self.lastconv(feat)
        tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear")
        return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]


class IFNet(nn.Module):
    """RIFE 4.x flow network (see ARCHS). Parameter names match the official .pkl files."""

    def __init__(self, version="4.26", scale=1.0):
        super().__init__()
        self.version = canonical_version(version)
        a = ARCHS[self.version]
        self.family = a["family"]
        enc = a["enc"]
        feat = self.family == "4.22"
        # Block 0 sees img0, img1, (f0, f1,) t. Later blocks see warped0,
        # warped1, (warped f0/f1,) t, mask, (8 feature channels,) and the
        # flow (4), which IFBlock concatenates itself.
        for i, c in enumerate(a["blocks"]):
            planes = 7 + 2 * enc if i == 0 else 12 + 2 * enc + (8 if feat else 0)
            setattr(self, f"block{i}", IFBlock(planes, c=c, out=13 if feat else 6))
        if a["head"]:
            self.encode = Head(a["head"], enc)
        self.scale_list = [s / scale for s in a["scales"]]
        self.flow_scale = scale

    def blocks(self):
        return [getattr(self, f"block{i}") for i in range(len(self.scale_list))]


def _grid_like(zero):
    """zero: [1,1,H,W]. Returns the backward-warp base grid [1,2,H,W] (FP32,
    -1..1 like torch.linspace) and the flow normalisers (W-1)/2, (H-1)/2.

    Built from cumulative sums of ones instead of linspace(W) so nothing in
    the graph depends on a Python int: H and W stay dynamic in the ONNX file.
    """
    z = zero.float()
    ix = torch.cumsum(z[:, :, :1, :] + 1.0, 3) - 1.0  # [1,1,1,W]: 0 .. W-1
    iy = torch.cumsum(z[:, :, :, :1] + 1.0, 2) - 1.0  # [1,1,H,1]: 0 .. H-1
    wm1 = ix[:, :, :, -1:]
    hm1 = iy[:, :, -1:, :]
    grid = torch.cat([z + (ix * 2.0 / wm1 - 1.0), z + (iy * 2.0 / hm1 - 1.0)], 1)
    return grid, wm1 * 0.5, hm1 * 0.5


def _warp(x, flow, grid, div_x, div_y):
    # Bilinear backward warp, border padding, align_corners=True (as upstream).
    # Always FP32, as in upstream warplayer.py: at 2560 px wide, FP16
    # normalised coordinates are only accurate to ~0.6 px, which shows up as
    # blur and ghosting. TensorRT 11 networks are strongly typed, so these
    # casts are honoured exactly in an FP16 engine.
    dtype = x.dtype
    flow = flow.float()
    flow = torch.cat([flow[:, 0:1] / div_x, flow[:, 1:2] / div_y], 1)
    g = (grid + flow).permute(0, 2, 3, 1)
    out = F.grid_sample(x.float(), g, mode="bilinear", padding_mode="border", align_corners=True)
    return out.to(dtype)


class RifeInterpolator(nn.Module):
    """img0, img1: [1,3,H,W] RGB in [0,1]; timestep: [1,1,1,1] in (0,1).
    Returns the [1,3,H,W] frame at that timestep.

    H and W must be multiples of pad_multiple(version, scale); DirectView's
    CUDA pack kernel pads with edge replication. With timestep_input=False the
    graph has t = `timestep` baked in and only two inputs.
    """

    def __init__(self, net: IFNet, timestep_input=True, timestep=0.5):
        super().__init__()
        self.net = net
        self.timestep_input = timestep_input
        self.timestep = float(timestep)

    def forward(self, img0, img1, timestep=None):
        n = self.net
        # The graph runs in the dtype of the inputs and weights (FP16 or FP32
        # export); only the warp is forced to FP32 (see _warp).
        img0 = img0.clamp(0.0, 1.0)
        img1 = img1.clamp(0.0, 1.0)
        has_enc = hasattr(n, "encode")
        if has_enc:
            f0 = n.encode(img0)
            f1 = n.encode(img1)
        zero = img0[:, :1] * 0.0
        t = zero + (timestep if self.timestep_input else self.timestep)
        grid, div_x, div_y = _grid_like(zero)
        warped0, warped1 = img0, img1
        flow = mask = feat = None
        for i, block in enumerate(n.blocks()):
            if flow is None:
                x = torch.cat((img0, img1, f0, f1, t), 1) if has_enc else torch.cat((img0, img1, t), 1)
                flow, mask, feat = block(x, None, scale=n.scale_list[i])
            else:
                parts = [warped0, warped1]
                if has_enc:
                    parts += [_warp(f0, flow[:, :2], grid, div_x, div_y), _warp(f1, flow[:, 2:4], grid, div_x, div_y)]
                parts += [t, mask]
                if n.family == "4.22":
                    parts.append(feat)
                fd, m, feat = block(torch.cat(parts, 1), flow, scale=n.scale_list[i])
                flow = flow + fd
                mask = mask + m if n.family == "4.6" else m
            warped0 = _warp(img0, flow[:, :2], grid, div_x, div_y)
            warped1 = _warp(img1, flow[:, 2:4], grid, div_x, div_y)
        mask = torch.sigmoid(mask)
        return warped0 * mask + warped1 * (1 - mask)


def _matches(state, version):
    ref = IFNet(version).state_dict()
    return set(ref) == set(state) and all(ref[k].shape == state[k].shape for k in ref)


def load_ifnet(checkpoint_path: str, version: str, scale: float = 1.0) -> IFNet:
    """Load an official flownet_v<version>.pkl (Practical-RIFE / vs-rife release)."""
    version = canonical_version(version)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.replace("module.", "", 1): v for k, v in state.items()
             if "teacher" not in k and "caltime" not in k}
    if not _matches(state, version):
        fits = [v for v in ARCHS if _matches(state, v)]
        hint = (f"It looks like RIFE {' / '.join(fits)}; pass --model {fits[0]}." if fits else
                "It does not match any supported RIFE version (" + ", ".join(ARCHS) + ").")
        raise RuntimeError(f"Checkpoint {checkpoint_path} does not match the RIFE {version} architecture. {hint}")
    net = IFNet(version, scale=scale)
    net.load_state_dict(state, strict=True)
    return net.eval()
