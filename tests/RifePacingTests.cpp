// Portable tests for the RIFE 30 -> 60 scheduler (no GPU needed).
#include "experimental/rife/RifeModelInfo.h"
#include "experimental/rife/RifePacer.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

static void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAILED: %s\n", what); std::abort(); }
}
static bool near(double a, double b, double eps = 0.05) { return std::fabs(a - b) <= eps; }

int main() {
    using namespace rife;
    require(ClassifyCadence(30.0) == InputCadence::Native30, "30 fps is native");
    require(ClassifyCadence(29.97) == InputCadence::Native30, "29.97 fps is native");
    require(ClassifyCadence(59.94) == InputCadence::Doubled60, "59.94 is doubled");
    require(ClassifyCadence(120.0) == InputCadence::Unsupported, "120 unsupported");
    require(ClassifyCadence(std::numeric_limits<double>::quiet_NaN()) == InputCadence::Unsupported, "NaN");

    // Steady 30 fps, 10 ms inference: every pair after the first produces a
    // midpoint, and real frames land on the even half-interval slot.
    {
        RifePacer p;
        const double T = 1000.0 / 30.0;
        std::vector<double> presents;
        auto r0 = p.OnFrame(0.0, 1, false);
        require(r0.presentRealNow && !r0.interpolate, "first frame shown at once");
        presents.push_back(0.0);
        int mids = 0;
        for (int i = 1; i <= 60; ++i) {
            const double t = i * T;
            auto r = p.OnFrame(t, 1 + i, false);
            require(!r.flushPendingReal, "timer always fired before next frame");
            require(r.interpolate, "consecutive pair interpolates");
            const double ready = t + 10.0;
            require(p.MidpointReady(t, ready), "10 ms is in time");
            presents.push_back(ready); ++mids;
            const double due = p.ScheduleReal(t, ready);
            require(near(due, t + T / 2), "real frame at half interval");
            p.RealPresented(due); presents.push_back(due);
        }
        require(mids == 60, "one generated frame per real frame");
        // Real-to-midpoint spacing: 16.67 ms real-to-next-mid minus inference
        // offset; generated + real = 2 presents per input interval => 60 fps.
        require(presents.size() == 121, "121 presents for 61 inputs");
    }

    // Slow GPU (20 ms > 90% of 16.7 ms): the midpoint is dropped, real shown.
    {
        RifePacer p;
        p.OnFrame(0.0, 1, false);
        auto r = p.OnFrame(33.3, 2, false);
        require(r.interpolate, "pair accepted");
        require(!p.MidpointReady(33.3, 53.3), "late midpoint rejected");
        require(p.LateMidpoints() == 1, "late counted");
    }

    // Next frame arrives before the scheduled real present: flush, no queue.
    {
        RifePacer p;
        p.OnFrame(0.0, 1, false);
        p.OnFrame(33.3, 2, false);
        p.ScheduleReal(33.3, 40.0);
        require(p.PendingReal(), "real pending");
        auto r = p.OnFrame(60.0, 3, false);
        require(r.flushPendingReal, "pending real flushed first");
        require(!p.PendingReal(), "nothing pending after flush");
    }

    // Dropped capture frame or scene cut: present real immediately, no midpoint.
    {
        RifePacer p;
        p.OnFrame(0.0, 1, false);
        auto gap = p.OnFrame(66.6, 3, false);
        require(gap.presentRealNow && !gap.interpolate, "gap does not interpolate across");
        auto cut = p.OnFrame(100.0, 4, true);
        require(cut.presentRealNow && !cut.interpolate, "scene cut passes through");
        require(p.SkippedPairs() == 3, "first + gap + cut skipped");
    }

    // Low-latency mode: real frame right after the minimum gap.
    {
        PacerConfig c; c.lowLatency = true; c.minGapMs = 4.0;
        RifePacer p(c);
        p.OnFrame(0.0, 1, false);
        p.OnFrame(33.3, 2, false);
        require(near(p.ScheduleReal(33.3, 43.3), 47.3), "low latency: mid + 4 ms");
    }

    // Interval estimate follows a 29.97 fps source and ignores a long pause.
    {
        RifePacer p;
        const double T = 1000.0 / 29.97;
        for (int i = 0; i < 200; ++i) p.OnFrame(i * T, 1 + i, false);
        require(near(p.IntervalMs(), T, 0.05), "interval converges to 33.37 ms");
        p.OnFrame(199 * T + 500.0, 201, false);
        require(near(p.IntervalMs(), T, 0.05), "pause ignored");
    }

    // 30-in-60 phase detection.
    {
        PhaseDetector d;
        for (std::uint64_t q = 1; q <= 20; ++q) d.Add(q, (q % 2) ? 6.0 : 0.0); // odd frames new
        require(d.NewContentParity() == 1, "odd parity carries content");
        d.Reset();
        for (std::uint64_t q = 1; q <= 4; ++q) d.Add(q, (q % 2) ? 0.0 : 6.0);
        require(d.NewContentParity() == -1, "needs a few frames to lock");
        for (std::uint64_t q = 5; q <= 20; ++q) d.Add(q, (q % 2) ? 0.0 : 6.0);
        require(d.NewContentParity() == 0, "even parity carries content");
        d.Reset();
        for (std::uint64_t q = 1; q <= 20; ++q) d.Add(q, 5.0);
        require(d.NewContentParity() == -1, "true 60 fps passes through");
        d.Reset();
        for (std::uint64_t q = 1; q <= 20; ++q) d.Add(q, 0.0);
        require(d.NewContentParity() == -1, "static image passes through");
        // Phase flips (game hitch): follows within a few frames.
        d.Reset();
        for (std::uint64_t q = 1; q <= 20; ++q) d.Add(q, (q % 2) ? 6.0 : 0.0);
        for (std::uint64_t q = 21; q <= 32; ++q) d.Add(q, (q % 2) ? 0.0 : 6.0);
        require(d.NewContentParity() == 0, "re-locks after a phase flip");
    }

    // Percentiles.
    {
        TimingStats s;
        require(s.Percentile(0.5) == 0.0, "empty stats");
        for (int i = 1; i <= 100; ++i) s.Add(i);
        require(near(s.Percentile(0.5), 50.5), "p50");
        require(near(s.Percentile(0.99), 99.01), "p99");
        for (int i = 0; i < 1000; ++i) s.Add(7.0);
        require(s.Count() == TimingStats::kCapacity && near(s.Percentile(0.95), 7.0), "ring wraps");
    }

    // Model sidecar written by tools/rife/export_onnx.py.
    {
        const std::string good = R"({
  "model": "rife-v4.26", "timestep": 0.5, "scale": 1.0, "capture": [2560, 1440],
  "padded": [2560, 1472], "precision": "fp16", "inputs": ["img0", "img1"], "output": "mid" })";
        ModelInfo m;
        require(ParseModelInfo(good, m).empty(), "good sidecar parses");
        require(m.paddedH == 1472 && m.captureW == 2560 && m.precision == "fp16", "fields");
        require(CheckModelFits(m, 2560, 1440, true, 1.0).empty(), "fits 1440p FP16 1.0");
        require(CheckModelFits(m, 1920, 1080, true, 1.0).find("1920") != std::string::npos, "size mismatch explained");
        require(!CheckModelFits(m, 2560, 1440, false, 1.0).empty(), "precision mismatch reported");
        require(!CheckModelFits(m, 2560, 1440, true, 0.5).empty(), "scale mismatch reported");

        std::string test = good;
        test.replace(test.find("rife-v4.26"), 10, "untrained-test-only");
        require(ParseModelInfo(test, m).find("random-weights") != std::string::npos, "test weights refused");
        std::string other = good;
        other.replace(other.find("rife-v4.26"), 10, "rife-v4.22");
        require(!ParseModelInfo(other, m).empty(), "other RIFE version refused");
        std::string badPad = good;
        badPad.replace(badPad.find("1472"), 4, "1440");
        require(!ParseModelInfo(badPad, m).empty(), "unpadded size refused");
    }

    std::puts("RIFE pacing and model tests passed");
}
