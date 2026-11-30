// Offline checks for NIRE's tiling planner (no GPU needed). The same cases are
// covered for the Python twin in tools/nire/tests/test_tiling.py.
#include "experimental/nire/NireTiling.h"

#include <cstdio>
#include <vector>

static int failures = 0;
static void Check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}

static bool Covers(int w, int h, int tile, int margin, int align) {
    std::vector<int> cover(static_cast<size_t>(w) * h, 0);
    for (const auto& t : nire::PlanTiles(w, h, tile, margin, align)) {
        if (t.srcW != std::min(tile, w) || t.srcH != std::min(tile, h)) return false;
        if (t.srcX < 0 || t.srcY < 0 || t.srcX + t.srcW > w || t.srcY + t.srcH > h) return false;
        if (t.srcX % align || t.srcY % align) return false;
        if (t.srcX > 0 && t.keepX < margin) return false;
        if (t.srcY > 0 && t.keepY < margin) return false;
        if (t.srcX + t.srcW < w && t.srcW - (t.keepX + t.keepW) < margin) return false;
        if (t.srcY + t.srcH < h && t.srcH - (t.keepY + t.keepH) < margin) return false;
        for (int y = 0; y < t.keepH; ++y)
            for (int x = 0; x < t.keepW; ++x) ++cover[static_cast<size_t>(t.srcY + t.keepY + y) * w + t.srcX + t.keepX + x];
    }
    for (int c : cover) if (c != 1) return false;
    return true;
}

int main() {
    Check(Covers(2560, 1440, 512, 20, 2), "1440p, 512 tiles, overlap 20");
    Check(Covers(1920, 1080, 384, 24, 2), "1080p, 384 tiles, overlap 24");
    Check(Covers(640, 360, 128, 16, 2), "small frame");
    Check(Covers(100, 60, 64, 8, 1), "odd sizes, align 1");
    Check(Covers(256, 144, 512, 20, 2), "tile larger than frame = one tile");

    // Golden plan shared with tools/nire (python: plan_tiles(1280, 720, 512, 20, 2)).
    const nire::Tile golden[] = {
        {0, 0, 512, 512, 0, 0, 470, 470},     {450, 0, 512, 512, 20, 0, 470, 470},
        {768, 0, 512, 512, 172, 0, 340, 470}, {0, 208, 512, 512, 0, 262, 470, 250},
        {450, 208, 512, 512, 20, 262, 470, 250}, {768, 208, 512, 512, 172, 262, 340, 250},
    };
    const auto plan = nire::PlanTiles(1280, 720, 512, 20, 2);
    bool same = plan.size() == std::size(golden);
    for (size_t i = 0; same && i < plan.size(); ++i) {
        const auto& a = plan[i]; const auto& b = golden[i];
        same = a.srcX == b.srcX && a.srcY == b.srcY && a.srcW == b.srcW && a.srcH == b.srcH &&
               a.keepX == b.keepX && a.keepY == b.keepY && a.keepW == b.keepW && a.keepH == b.keepH;
    }
    Check(same, "C++ plan matches the Python planner");

    bool threw = false;
    try { nire::PlanTiles(1000, 1000, 40, 20, 2); } catch (const std::invalid_argument&) { threw = true; }
    Check(threw, "too-small tile is rejected");

    nire::Scale s{3, 2};
    Check(s.Out(2560) == 3840 && s.Out(1440) == 2160, "x1.5 scale maps 1440p to 2160p");

    if (failures) { std::printf("%d NIRE test(s) failed\n", failures); return 1; }
    std::printf("NIRE tests passed\n");
    return 0;
}
