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

#include <algorithm>
#include <stdexcept>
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

// Scale is shuffle / unshuffle, e.g. 3/2 for 1440p -> 2160p.
struct Scale {
    int num = 1, den = 1;
    int Out(int v) const { return v * num / den; }
};

} // namespace nire
