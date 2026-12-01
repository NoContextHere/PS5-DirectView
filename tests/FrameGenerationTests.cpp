#include "FrameGeneration.h"
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

static void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::abort(); }
}

// Drives the cadence the way D3DRenderer::Render does: plan, convert, measure
// (the GPU readback arrives `lag` frames later), and records which sequences
// got a generated midpoint.
struct Feed {
    FrameGenerationCadence c;
    std::deque<std::pair<std::uint64_t, double>> inFlight;
    int lag = 0;
    std::vector<std::uint64_t> midpoints;
    std::uint64_t compared = 0;

    void Frame(std::uint64_t seq, double diffFromPrevious, double fps = 60.0, bool enabled = true,
               bool uploadOk = true) {
        const auto p = c.Next(enabled, fps, seq);
        if (!p.active) { inFlight.clear(); return; }
        if (!uploadOk) return;
        c.Converted(seq);
        if (p.compare) { ++compared; inFlight.emplace_back(seq, diffFromPrevious); }
        while (static_cast<int>(inFlight.size()) > lag) {
            c.AddMeasurement(inFlight.front().first, inFlight.front().second);
            inFlight.pop_front();
        }
        if (p.midpoint) midpoints.push_back(seq);
    }
    // 30 fps game in 60 Hz: frames of parity `newParity` bring new content.
    void Run30(std::uint64_t from, std::uint64_t to, int newParity, double motion = 6.0) {
        for (std::uint64_t s = from; s <= to; ++s)
            Frame(s, static_cast<int>(s & 1) == newParity ? motion : 0.0);
    }
    int MidpointsIn(std::uint64_t from, std::uint64_t to) const {
        int n = 0;
        for (auto s : midpoints) n += s >= from && s <= to;
        return n;
    }
    bool AllMidpointsHaveParity(int parity, std::uint64_t from = 0) const {
        for (auto s : midpoints)
            if (s >= from && static_cast<int>(s & 1) != parity) return false;
        return true;
    }
};

static void InactiveTests() {
    FrameGenerationCadence c;
    require(!c.Next(false, 60, 1).active, "disabled");
    require(!c.Next(true, 30, 2).active, "30 fps capture is not 30-in-60");
    require(!c.Next(true, 120, 3).active, "120 Hz capture");
    require(!c.Next(true, 50, 4).active, "50 Hz capture");
    require(!c.Next(true, std::numeric_limits<double>::quiet_NaN(), 5).active, "NaN fps");
    auto p = c.Next(true, 59.94, 6);
    require(p.active && !p.compare && !p.midpoint, "first frame: nothing to compare with");
    c.Converted(6);
    p = c.Next(true, 59.94, 7);
    require(p.active && p.compare && !p.midpoint, "second frame compares but is not locked yet");
}

static void LocksOnOddAndEvenParity() {
    for (int parity = 0; parity <= 1; ++parity) {
        Feed f;
        f.Run30(1, 120, parity);
        require(f.c.Phase() == FramePhaseState::HalfRate, "30-in-60 detected");
        require(f.c.NewContentParity() == parity, "found the parity of the new frames");
        require(f.MidpointsIn(1, 8) == 0, "no midpoints before the detector locks");
        require(f.AllMidpointsHaveParity(parity), "midpoints only in front of new game frames");
        require(f.MidpointsIn(21, 120) == 50, "every new game frame gets a midpoint once locked");
    }
}

static void LagTolerant() {
    // GPU readback a few frames late still locks and keeps the right parity.
    Feed f;
    f.lag = 3;
    f.Run30(1, 120, 1);
    require(f.c.NewContentParity() == 1 && f.AllMidpointsHaveParity(1), "late measurements");
    require(f.MidpointsIn(21, 120) == 50, "late measurements: every new frame");
}

static void SixtyFpsAndStaticPassThrough() {
    Feed f;
    for (std::uint64_t s = 1; s <= 200; ++s) f.Frame(s, 5.0); // every capture frame is new
    require(f.c.Phase() == FramePhaseState::FullRate, "60 fps game is full rate");
    require(f.midpoints.empty(), "a 60 fps game is never cut to 30 fps");

    Feed g;
    for (std::uint64_t s = 1; s <= 200; ++s) g.Frame(s, 0.0);
    require(g.c.Phase() == FramePhaseState::Static && g.midpoints.empty(), "static picture passes through");

    // A 30 fps game with an animated 60 fps HUD: both parities change, so it
    // is treated as 60 fps (passed through) rather than sampling the HUD at 30.
    Feed h;
    for (std::uint64_t s = 1; s <= 200; ++s) h.Frame(s, (s & 1) ? 6.0 : 2.0);
    require(h.midpoints.empty(), "60 fps HUD over a 30 fps game passes through");
}

static void SwitchesBetweenModes() {
    // A game that goes 30 -> 60 -> 30 fps (menu vs gameplay).
    Feed f;
    f.Run30(1, 100, 1);
    for (std::uint64_t s = 101; s <= 200; ++s) f.Frame(s, 5.0);
    require(f.MidpointsIn(111, 200) == 0, "stops generating once the game runs at 60");
    f.Run30(201, 300, 0);
    require(f.c.NewContentParity() == 0 && f.MidpointsIn(221, 300) == 40, "picks 30 fps up again");
    require(f.AllMidpointsHaveParity(0, 221), "with the new parity");
}

static void HitchRelocks() {
    // A game frame held for three capture ticks moves the new frames to the
    // other parity. The detector follows within a few frames; until then the
    // midpoints land on repeats, where they equal the real frame.
    Feed f;
    f.Run30(1, 100, 1);
    f.Frame(101, 0.0); // the new frame due at 101 is late
    f.Run30(102, 200, 0);
    require(f.c.NewContentParity() == 0, "re-locked after a hitch");
    require(f.AllMidpointsHaveParity(0, 116), "midpoints back in front of new frames");
    require(f.MidpointsIn(116, 200) == 43, "every new frame again after re-locking");
}

static void GapsAndFailures() {
    Feed f;
    f.Run30(1, 60, 1);
    require(f.MidpointsIn(59, 59) == 1, "locked");
    // Capture drop: frame 62 is never delivered. 63 can't be compared with
    // 61, so it is shown as it is; 65 gets a midpoint again.
    f.Frame(61, 6.0);
    f.Frame(63, 6.0);
    require(f.MidpointsIn(61, 63) == 1 && f.MidpointsIn(63, 63) == 0, "no midpoint across a capture gap");
    f.Frame(64, 0.0);
    f.Frame(65, 6.0);
    require(f.MidpointsIn(65, 65) == 1, "generation resumes after a gap");
    // Upload failure: frame 66 never reaches the GPU, so 67 isn't compared.
    f.Frame(66, 0.0, 60, true, false);
    const auto compared = f.compared;
    f.Frame(67, 6.0);
    require(f.compared == compared && f.MidpointsIn(67, 67) == 0, "no midpoint after an upload failure");
    f.Run30(68, 80, 1);
    require(f.MidpointsIn(69, 69) == 1, "and generation resumes");
}

static void ResetsForgetTheLock() {
    Feed f;
    f.Run30(1, 60, 1);
    f.Frame(61, 6.0, 60, false); // switched off
    require(f.c.Phase() == FramePhaseState::Locking, "off forgets the lock");
    f.Run30(62, 68, 1);
    require(f.MidpointsIn(62, 68) == 0, "turning it back on locks again first");
    f.Frame(69, 6.0, 30.0); // capture switched to 30 fps
    require(f.c.Phase() == FramePhaseState::Locking, "format change forgets the lock");

    Feed g;
    g.Run30(1, 60, 1);
    g.Run30(1, 6, 1); // source restart: sequence numbers start over
    require(g.MidpointsIn(1, 6) == 0, "a source restart locks again first");
    g.Run30(7, 60, 1);
    require(g.c.NewContentParity() == 1, "re-locked after a restart");
}

int main() {
    InactiveTests();
    LocksOnOddAndEvenParity();
    LagTolerant();
    SixtyFpsAndStaticPassThrough();
    SwitchesBetweenModes();
    HitchRelocks();
    GapsAndFailures();
    ResetsForgetTheLock();
    std::puts("Frame generation cadence tests passed");
}
