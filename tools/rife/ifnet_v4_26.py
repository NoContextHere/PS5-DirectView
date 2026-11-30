# RIFE v4.26 IFNet architecture, used only to export the model to ONNX.
#
# Adapted from vs-rife 5.7.0 (vsrife/IFNet_HDv3_v4_26.py and warplayer.py),
# Copyright (c) 2021 HolyWu, MIT License, which is itself based on
# Practical-RIFE, Copyright (c) 2021 hzwer, MIT License.
# See third_party/rife/LICENSE for both notices.
#
# Changes from upstream for DirectView:
#   * The sampling grid and flow normaliser are computed inside the module
#     from the (fixed) input size instead of being passed in as tensors.
#   * RifeMidpoint wraps IFNet so the exported graph takes two RGB frames and
#     returns the t = 0.5 midpoint, the only timestep DirectView's 30 -> 60
#     cadence needs. The encoder features are computed inside the graph.
# The layer layout and parameter names are unchanged, so the official
# flownet_v4.26.pkl state dict loads without remapping.

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                  padding=padding, dilation=dilation, bias=True),
        nn.LeakyReLU(0.2, True),
    )


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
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
    def __init__(self, in_planes, c=64):
        super().__init__()
        self.conv0 = nn.Sequential(conv(in_planes, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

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
    """RIFE v4.26 flow network. Parameter names match flownet_v4.26.pkl."""

    def __init__(self, scale=1.0):
        super().__init__()
        self.block0 = IFBlock(7 + 8, c=192)
        self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
        self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
        self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
        self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
        self.encode = Head()
        self.scale_list = [16 / scale, 8 / scale, 4 / scale, 2 / scale, 1 / scale]


def _warp(x, flow, grid, flow_div):
    # Bilinear backward warp, border padding, align_corners=True (as upstream).
    # Always FP32, as in upstream warplayer.py: at 2560 px wide, FP16
    # normalised coordinates are only accurate to ~0.6 px, which shows up as
    # blur and ghosting. TensorRT 11 networks are strongly typed, so these
    # casts are honoured exactly in an FP16 engine.
    dtype = x.dtype
    flow = flow.float()
    flow = torch.cat([flow[:, 0:1] / flow_div[0], flow[:, 1:2] / flow_div[1]], 1)
    g = (grid + flow).permute(0, 2, 3, 1)
    out = F.grid_sample(x.float(), g, mode="bilinear", padding_mode="border", align_corners=True)
    return out.to(dtype)


def pad_multiple(scale):
    """Input height/width must be a multiple of this for the given flow scale."""
    return max(64, int(64 / scale))


class RifeMidpoint(nn.Module):
    """img0, img1: [1,3,H,W] RGB in [0,1] -> [1,3,H,W] midpoint (t = 0.5).

    H and W must already be padded to pad_multiple(scale); DirectView's CUDA
    pack kernel does that with edge replication.
    """

    def __init__(self, net: IFNet, height: int, width: int, timestep: float = 0.5):
        super().__init__()
        m = pad_multiple(16 / net.scale_list[0])
        if height % m or width % m:
            raise ValueError(f"height/width must be multiples of {m}, got {width}x{height}")
        self.net = net
        # Only the 1-D ramps are stored; the full-size grid and timestep plane
        # are built in the graph so the ONNX file stays close to the weight size.
        self.register_buffer("hor", torch.linspace(-1.0, 1.0, width).view(1, 1, 1, width),
                             persistent=False)
        self.register_buffer("ver", torch.linspace(-1.0, 1.0, height).view(1, 1, height, 1),
                             persistent=False)
        self.register_buffer("flow_div", torch.tensor([(width - 1.0) / 2.0, (height - 1.0) / 2.0]),
                             persistent=False)
        self.timestep = float(timestep)

    def forward(self, img0, img1):
        n = self.net
        # The graph runs in the dtype of the inputs and weights (FP16 or FP32
        # export); only the warp is forced to FP32 (see _warp).
        img0 = img0.clamp(0.0, 1.0)
        img1 = img1.clamp(0.0, 1.0)
        f0 = n.encode(img0)
        f1 = n.encode(img1)
        zero = img0[:, :1] * 0.0
        t = zero + self.timestep
        zf = zero.float()
        grid = torch.cat([zf + self.hor, zf + self.ver], 1)
        blocks = [n.block0, n.block1, n.block2, n.block3, n.block4]
        warped0, warped1 = img0, img1
        flow = mask = feat = None
        for i, block in enumerate(blocks):
            if flow is None:
                flow, mask, feat = block(torch.cat((img0, img1, f0, f1, t), 1), None,
                                         scale=n.scale_list[i])
            else:
                wf0 = _warp(f0, flow[:, :2], grid, self.flow_div)
                wf1 = _warp(f1, flow[:, 2:4], grid, self.flow_div)
                fd, mask, feat = block(
                    torch.cat((warped0, warped1, wf0, wf1, t, mask, feat), 1), flow,
                    scale=n.scale_list[i])
                flow = flow + fd
            warped0 = _warp(img0, flow[:, :2], grid, self.flow_div)
            warped1 = _warp(img1, flow[:, 2:4], grid, self.flow_div)
        mask = torch.sigmoid(mask)
        return warped0 * mask + warped1 * (1 - mask)


def load_ifnet(checkpoint_path: str, scale: float = 1.0) -> IFNet:
    """Load the official flownet_v4.26.pkl (Practical-RIFE / vs-rife release)."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.replace("module.", "", 1): v for k, v in state.items() if "teacher" not in k
             and "caltime" not in k}
    net = IFNet(scale=scale)
    hint = "Make sure the file is flownet_v4.26.pkl, not another RIFE version."
    try:
        missing, unexpected = net.load_state_dict(state, strict=False)
    except RuntimeError as e:  # tensor shape mismatch: a different RIFE version
        raise RuntimeError(f"Checkpoint does not match the RIFE v4.26 architecture. {hint}\n{e}") from None
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint does not match the RIFE v4.26 architecture. "
            f"Missing: {missing[:5]}{'...' if len(missing) > 5 else ''}; "
            f"unexpected: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}. {hint}")
    return net.eval()
