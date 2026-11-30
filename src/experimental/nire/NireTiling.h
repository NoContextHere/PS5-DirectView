#pragma once
// Overlap-crop tiling for NIRE. Header-only and platform-neutral so it is
// unit-tested on every platform (tests/NireTests.cpp). Must stay identical to
// tools/nire/nire/tiling.py.
//
// Every tile has the same input size (TensorRT engines are fastest with one
// shape). Tiles near the right/bottom edge are shifted inward instead of
// shrunk. Every output pixel is taken from a tile in which it is at least
// `margin` input pixels away from any tile edge that is not also an image edge,
// so with margin >= the model's receptive radius, tiled output equals
// full-frame output exactly.

#include "NireResample.h"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nire {

struct Tile {
    int srcX = 0, srcY = 0, srcW = 0, srcH = 0;     // input window (input pixels)
    int keepX = 0, keepY = 0, keepW = 0, keepH = 0; // kept part, relative to the window
};

struct AxisSpan { int window, keepStart, keepEnd; };

inline std::vector<AxisSpan> PlanAxis(int length, int tile, int margin, int align) {
    if (tile >= length) return {{0, 0, length}};
    int step = tile - 2 * margin - (align - 1);
    step -= step % align;
    if (step <= 0) throw std::invalid_argument("tile size is too small for this overlap");
    std::vector<AxisSpan> out;
    for (int keepStart = 0; keepStart < length; keepStart += step) {
        const int keepEnd = std::min(length, keepStart + step);
        int win = std::max(0, std::min(keepStart - margin, length - tile));
        win -= win % align;
        out.push_back({win, keepStart, keepEnd});
    }
    return out;
}

// align = the model's unshuffle factor; width, height and tile must be multiples of it.
inline std::vector<Tile> PlanTiles(int width, int height, int tile, int margin, int align) {
    if (align <= 0 || width % align || height % align || tile % align)
        throw std::invalid_argument("width, height and tile must be multiples of the model's input multiple");
    std::vector<Tile> tiles;
    for (const auto& y : PlanAxis(height, tile, margin, align))
        for (const auto& x : PlanAxis(width, tile, margin, align))
            tiles.push_back({x.window, y.window, std::min(tile, width), std::min(tile, height),
                             x.keepStart - x.window, y.keepStart - y.window,
                             x.keepEnd - x.keepStart, y.keepEnd - y.keepStart});
    return tiles;
}

struct Size { int w = 0, h = 0; };

// PlanTiles cuts square tiles of side T to the frame, so every tile it makes is
// {min(T, width), min(T, height)}. Returns the T that makes tiles of exactly
// `shape` for a `frame`-sized input, or 0 when no T does (e.g. a fixed-size
// model whose input is not square and not cut by the frame edge).
inline int TileSideForShape(Size shape, Size frame, int align) {
    const int side = std::max(shape.w, shape.h);
    if (shape.w <= 0 || shape.h <= 0 || align <= 0 || shape.w % align || shape.h % align) return 0;
    return std::min(side, frame.w) == shape.w && std::min(side, frame.h) == shape.h ? side : 0;
}

// Scale is shuffle / unshuffle, e.g. 3/2 for 1440p -> 2160p.
struct Scale {
    int num = 1, den = 1;
    int Out(int v) const { return v * num / den; }
};

inline int RoundUp(int v, int multiple) { return multiple <= 1 ? v : (v + multiple - 1) / multiple * multiple; }

inline int Gcd(int a, int b) { while (b) { const int t = a % b; a = b; b = t; } return a < 0 ? -a : a; }
inline int Lcm(int a, int b) { return a / Gcd(a, b) * b; }

// The output size: the model's native size, or, when that is bigger than the
// box (e.g. a x2 model on 1440p gives 5120x2880 for a 4K box), the largest
// size with the same aspect that fits. Never bigger than native.
inline Size FitWithin(int nativeW, int nativeH, int boxW, int boxH) {
    if (boxW <= 0 || boxH <= 0 || (nativeW <= boxW && nativeH <= boxH)) return {nativeW, nativeH};
    const double s = std::min(static_cast<double>(boxW) / nativeW, static_cast<double>(boxH) / nativeH);
    Size out{static_cast<int>(nativeW * s + 0.5), static_cast<int>(nativeH * s + 0.5)};
    out.w = std::clamp(out.w, 1, boxW);
    out.h = std::clamp(out.h, 1, boxH);
    return out;
}

// Output pixels whose centres fall inside native pixels [a, b), when a native
// length `nativeLen` is resampled to `destLen`. Adjacent native ranges give
// adjacent, non-overlapping output ranges, so tiles still cover every output
// pixel exactly once after resampling. Integer arithmetic only (no rounding drift).
inline std::pair<int, int> DestSpan(long long a, long long b, long long nativeLen, long long destLen) {
    auto first = [&](long long n) { // ceil((n * destLen) / nativeLen - 0.5)
        const long long num = 2 * n * destLen - nativeLen, den = 2 * nativeLen;
        const long long q = num >= 0 ? (num + den - 1) / den : -((-num) / den);
        return static_cast<int>(std::clamp(q, 0LL, destLen));
    };
    return {first(a), first(b)};
}

// One UnpackMap per tile: where its output tensor sits in the native image and
// which destination pixels it writes (each destination pixel by exactly one tile).
// `native` is the valid output size (input size x scale, padding excluded).
inline std::vector<UnpackMap> PlanUnpack(const std::vector<Tile>& tiles, Scale s, Size native, Size dest) {
    std::vector<UnpackMap> maps;
    maps.reserve(tiles.size());
    for (const auto& t : tiles) {
        UnpackMap m;
        m.tensorW = s.Out(t.srcW); m.tensorH = s.Out(t.srcH);
        m.originX = s.Out(t.srcX); m.originY = s.Out(t.srcY);
        m.nativeW = native.w; m.nativeH = native.h;
        m.destW = dest.w; m.destH = dest.h;
        const auto xs = DestSpan(s.Out(t.srcX + t.keepX), s.Out(t.srcX + t.keepX + t.keepW), native.w, dest.w);
        const auto ys = DestSpan(s.Out(t.srcY + t.keepY), s.Out(t.srcY + t.keepY + t.keepH), native.h, dest.h);
        m.dstX0 = xs.first; m.dstX1 = xs.second;
        m.dstY0 = ys.first; m.dstY1 = ys.second;
        maps.push_back(m);
    }
    return maps;
}

} // namespace nire
