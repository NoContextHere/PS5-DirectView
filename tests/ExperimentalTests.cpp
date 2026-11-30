// Offline checks for the experimental-stage plumbing (no GPU needed).
#include "experimental/nire/NireSettings.h"
#include "experimental/rife/RifeSettings.h"

#include <cstdio>

static int failures = 0;
static void Check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}

int main() {
    StageTimer<256> timer;
    double median = -1, p95 = -1, p99 = -1;
    timer.Percentiles(median, p95, p99);
    Check(median == 0 && p95 == 0 && p99 == 0, "empty timer reports zeros");
    for (int i = 100; i >= 1; --i) timer.Add(i); // out of order on purpose
    timer.Percentiles(median, p95, p99);
    Check(median >= 50 && median <= 51, "median of 1..100");
    Check(p95 == 95, "p95 of 1..100");
    Check(p99 == 99, "p99 of 1..100");
    for (int i = 0; i < 1000; ++i) timer.Add(5.0); // window rolls over
    timer.Percentiles(median, p95, p99);
    Check(timer.Count() == 256 && median == 5 && p99 == 5, "rolling window forgets old samples");

    NireSettings n;
    n.outputSize = 9; n.tileMode = -3; n.tileSize = 1000; n.tileOverlap = 999;
    n.Clamp();
    Check(n.outputSize == 1 && n.tileMode == 0, "NIRE enums clamp");
    Check(NireSettings{}.outputSize == 1, "NIRE fits 4K by default");
    Check(n.tileSize == 1024 && n.tileSize % 64 == 0, "NIRE tile size snaps to 64");
    Check(n.tileOverlap == 128, "NIRE overlap clamps");
    Check(!NireSettings{}.enabled, "NIRE starts off");

    RifeSettings r;
    r.backend = 7; r.multiplier = 1; r.pacing = 5;
    r.Clamp();
    Check(r.backend == 1 && r.multiplier == 2 && r.pacing == 1, "RIFE enums clamp");
    Check(!RifeSettings{}.enabled, "RIFE starts off");
    Check(RifeSettings{}.pacing == 0 && RifeSettings{}.protectStatic, "RIFE defaults: smooth pacing, still-pixel protection on");

    std::printf(failures ? "%d failure(s)\n" : "All experimental tests passed\n", failures);
    return failures ? 1 : 0;
}
