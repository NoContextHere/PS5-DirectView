#pragma once
// Per-pixel math of NIRE's unpack/resample step, shared by the CUDA kernel
// (NireKernels.cu) and the CPU unit tests (tests/NireTests.cpp), so the tests
// check the exact code the GPU runs: tiles + resampling must give the same
// image as one full-frame pass, and no output pixel may be missed or doubled.
//
// Plain C++ with no CUDA headers; NIRE_HD marks functions for both sides.

#include <math.h>

#if defined(__CUDACC__)
#define NIRE_HD __host__ __device__
#else
#define NIRE_HD
#endif

namespace nire {

// Where a tile's output tensor sits in the model's native output image, and
// how native pixels map to the destination texture.
struct UnpackMap {
    int tensorW = 0, tensorH = 0;      // output tensor size (planar, >= 3 channels)
    int originX = 0, originY = 0;      // native output pixel of tensor (0, 0)
    int nativeW = 0, nativeH = 0;      // valid native output size of the whole image (padding excluded)
    int destW = 0, destH = 0;          // size of the destination texture
    int dstX0 = 0, dstY0 = 0, dstX1 = 0, dstY1 = 0; // destination pixels this call writes, [x0, x1) x [y0, y1)
};

NIRE_HD inline int ClampInt(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Native pixels per destination pixel, as the kernel uses it (computed once on the host).
inline float Ratio(int nativeLen, int destLen) {
    return static_cast<float>(static_cast<double>(nativeLen) / static_cast<double>(destLen));
}

// Filters destination pixel (dx, dy) from the tensor. `fetch(tx, ty, c)`
// returns channel c of tensor pixel (tx, ty) as float. Tent filter whose
// half-width is the native/destination ratio (at least one native pixel):
// downscaling averages every native pixel it covers (no aliasing), and
// upscaling is bilinear. Taps outside the tensor or past the valid image are
// clamped to the nearest valid pixel; with tile overlap >= the filter radius
// that only happens at real image edges, so tiles match a full-frame pass.
template <typename Fetch>
NIRE_HD inline void ResamplePixel(const UnpackMap& m, float rx, float ry, int dx, int dy, const Fetch& fetch,
                                  float out[3]) {
    const float nx = (static_cast<float>(dx) + 0.5f) * rx - 0.5f; // pixel centre in native coordinates
    const float ny = (static_cast<float>(dy) + 0.5f) * ry - 0.5f;
    const float hx = rx > 1.0f ? rx : 1.0f, hy = ry > 1.0f ? ry : 1.0f;
    const int loX = m.originX, hiX = (m.originX + m.tensorW < m.nativeW ? m.originX + m.tensorW : m.nativeW) - 1;
    const int loY = m.originY, hiY = (m.originY + m.tensorH < m.nativeH ? m.originY + m.tensorH : m.nativeH) - 1;
    const int x0 = static_cast<int>(ceilf(nx - hx)), x1 = static_cast<int>(floorf(nx + hx));
    const int y0 = static_cast<int>(ceilf(ny - hy)), y1 = static_cast<int>(floorf(ny + hy));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, total = 0.0f;
    for (int iy = y0; iy <= y1; ++iy) {
        const float wy = 1.0f - fabsf(static_cast<float>(iy) - ny) / hy;
        if (wy <= 0.0f) continue;
        const int ty = ClampInt(iy, loY, hiY) - m.originY;
        for (int ix = x0; ix <= x1; ++ix) {
            const float wx = 1.0f - fabsf(static_cast<float>(ix) - nx) / hx;
            if (wx <= 0.0f) continue;
            const float w = wx * wy;
            const int tx = ClampInt(ix, loX, hiX) - m.originX;
            a0 += w * fetch(tx, ty, 0);
            a1 += w * fetch(tx, ty, 1);
            a2 += w * fetch(tx, ty, 2);
            total += w;
        }
    }
    const float inv = total > 0.0f ? 1.0f / total : 0.0f;
    out[0] = a0 * inv;
    out[1] = a1 * inv;
    out[2] = a2 * inv;
}

} // namespace nire
