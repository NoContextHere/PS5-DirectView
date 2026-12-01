// Portable tests for RIFE frame-generation scheduling and model sidecars (no GPU needed).
#include "experimental/rife/RifeAsync.h"
#include "experimental/rife/RifeModelInfo.h"
#include "experimental/rife/RifePacer.h"
#include <atomic>
#include <memory>
#include <stdexcept>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <limits>
#include <string>
#include <vector>

static void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAILED: %s\n", what); std::abort(); }
}
static bool near(double a, double b, double eps = 0.05) { return std::fabs(a - b) <= eps; }

using namespace rife;

// Drives a FramePacer like RifeStage does, with the timer firing exactly on
// time. Returns every present time; `real` gets the real-frame delays.
static std::vector<double> Simulate(FramePacer& p, double interval, int pictures, double (*inference)(int),
                                    std::vector<double>* realDelay = nullptr) {
    std::vector<double> presents;
    for (int i = 0; i < pictures; ++i) {
        const double a = i * interval;
        const auto arrival = p.OnPicture(a, interval);
        require(!arrival.presentRealNow, "the timer always fired before the next picture");
        if (i == 0) { presents.push_back(a); p.OtherPresented(a); continue; } // no pair yet
        const double ready = a + inference(i);
        const double due = p.PlanMidpoint(ready);
        require(due >= ready, "a midpoint is never shown before it exists");
        require(p.DueAt(due - 1.0) == FramePacer::Due::None && p.DueAt(due) == FramePacer::Due::Mid, "mid due on time");
        presents.push_back(due);
        const double realDue = p.MidPresented(due);
        require(p.DueAt(realDue) == FramePacer::Due::Real && near(p.NextDueMs(), realDue), "real due on time");
        presents.push_back(realDue);
        p.RealPresented(realDue);
        if (realDelay) realDelay->push_back(realDue - a);
    }
    return presents;
}

static double Jittered10(int i) { return 10.0 + 0.5 * std::sin(i * 1.7); }  // 9.5 .. 10.5 ms
static double Fast5(int i) { return 5.0 + 0.2 * std::cos(i * 0.9); }

static void CadenceTests() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto d = DecideCadence(30.0, PhaseState::Locking, 60.0);
    require(d.kind == CadenceKind::EveryFrame && near(d.outputFps, 60.0) && near(d.pictureIntervalMs, 33.33, 0.01),
            "30 fps capture -> 60");
    require(DecideCadence(29.97, PhaseState::Locking, 59.0).kind == CadenceKind::EveryFrame, "29.97 on a 59 Hz mode");
    require(DecideCadence(30.0, PhaseState::Locking, 0.0).kind == CadenceKind::EveryFrame, "unknown display = 60 Hz");
    require(DecideCadence(25.0, PhaseState::Locking, 50.0).kind == CadenceKind::EveryFrame, "25 fps on 50 Hz");
    require(DecideCadence(30.0, PhaseState::Locking, 50.0).kind == CadenceKind::PassThrough, "60 output on a 50 Hz display");

    d = DecideCadence(59.94, PhaseState::HalfRate, 60.0);
    require(d.kind == CadenceKind::Alternate && near(d.outputFps, 59.94) && near(d.pictureIntervalMs, 33.37, 0.01),
            "30 fps game in 60 Hz -> 60");
    d = DecideCadence(60.0, PhaseState::FullRate, 60.0);
    require(d.kind == CadenceKind::PassThrough && std::string(d.why).find("120 Hz") != std::string::npos,
            "60 fps game on a 60 Hz display: explained pass-through");
    d = DecideCadence(60.0, PhaseState::FullRate, 144.0);
    require(d.kind == CadenceKind::EveryFrame && near(d.outputFps, 120.0) && near(d.pictureIntervalMs, 16.67, 0.01),
            "60 fps game on 144 Hz -> 120");
    require(DecideCadence(59.94, PhaseState::FullRate, 119.0).kind == CadenceKind::EveryFrame, "59.94 on 119 Hz");
    require(DecideCadence(60.0, PhaseState::Locking, 144.0).kind == CadenceKind::PassThrough, "locking passes through");
    require(DecideCadence(60.0, PhaseState::Static, 144.0).kind == CadenceKind::PassThrough, "static passes through");
    d = DecideCadence(120.0, PhaseState::HalfRate, 120.0);
    require(d.kind == CadenceKind::Alternate && near(d.outputFps, 120.0), "60 fps game in a 120 Hz capture -> 120");
    require(DecideCadence(120.0, PhaseState::FullRate, 144.0).kind == CadenceKind::PassThrough, "240 needs 240 Hz");
    require(DecideCadence(45.0, PhaseState::FullRate, 144.0).kind == CadenceKind::PassThrough, "45 fps unsupported");
    require(DecideCadence(nan, PhaseState::Locking, 60.0).kind == CadenceKind::PassThrough, "NaN");
    require(NeedsPhaseDetection(59.94) && NeedsPhaseDetection(50.0) && NeedsPhaseDetection(119.88), "phase ranges");
    require(!NeedsPhaseDetection(30.0) && !NeedsPhaseDetection(75.0), "no phase detection at 30 / 75");
}

static void PhaseTests() {
    PhaseDetector d;
    require(d.State() == PhaseState::Locking, "starts locking");
    for (std::uint64_t q = 1; q <= 20; ++q) d.Add(q, (q % 2) ? 6.0 : 0.0); // odd frames new
    require(d.State() == PhaseState::HalfRate && d.NewContentParity() == 1, "odd parity carries content");
    d.Reset();
    for (std::uint64_t q = 1; q <= 4; ++q) d.Add(q, (q % 2) ? 0.0 : 6.0);
    require(d.NewContentParity() == -1 && d.State() == PhaseState::Locking, "needs a few frames to lock");
    for (std::uint64_t q = 5; q <= 20; ++q) d.Add(q, (q % 2) ? 0.0 : 6.0);
    require(d.NewContentParity() == 0, "even parity carries content");
    d.Reset();
    for (std::uint64_t q = 1; q <= 20; ++q) d.Add(q, 5.0);
    require(d.State() == PhaseState::FullRate && d.NewContentParity() == -1, "true 60 fps is full rate");
    d.Reset();
    for (std::uint64_t q = 1; q <= 20; ++q) d.Add(q, 0.0);
    require(d.State() == PhaseState::Static, "static image");
    // Phase flips (game hitch): follows within a few frames.
    d.Reset();
    for (std::uint64_t q = 1; q <= 20; ++q) d.Add(q, (q % 2) ? 6.0 : 0.0);
    for (std::uint64_t q = 21; q <= 32; ++q) d.Add(q, (q % 2) ? 0.0 : 6.0);
    require(d.NewContentParity() == 0, "re-locks after a phase flip");
}

static void PacerTests() {
    const double T30 = 1000.0 / 30.0, T60 = 1000.0 / 60.0;

    // Smooth, 30 -> 60 with 9.5..10.5 ms inference: after warm-up every
    // output frame is on screen for the same time (16.7 ms), and real frames
    // wait the midpoint delay (90th percentile + 1 ms) plus half an interval.
    {
        FramePacer p;
        std::vector<double> delay;
        const auto t = Simulate(p, T30, 61, Jittered10, &delay);
        require(t.size() == 121, "two presents per picture after the first");
        for (size_t i = 21; i + 1 < t.size(); ++i)
            require(near(t[i + 1] - t[i], T30 / 2, 0.6), "smooth: even spacing");
        require(p.MidpointDelayMs() > 10.4 && p.MidpointDelayMs() < 11.6, "smooth: delay = p90 + 1 ms");
        require(near(delay.back(), p.MidpointDelayMs() + T30 / 2, 0.01), "smooth: real frame waits delay + half");
        require(near(p.RealDelayMs(), delay.back(), 0.01), "RealDelayMs matches the schedule");
        require(p.LateMidpoints() == 0 && p.DroppedMidpoints() == 0, "nothing late or dropped");
    }

    // Low latency: midpoint when ready, real frame half an interval after it
    // arrived (uneven spacing when inference is slow, by design).
    {
        PacerConfig c; c.mode = PacingMode::LowLatency;
        FramePacer p(c);
        std::vector<double> delay;
        const auto t = Simulate(p, T30, 31, Jittered10, &delay);
        for (double d : delay) require(near(d, T30 / 2, 0.01), "low latency: real frame at half interval");
        require(near(t[1] - 1 * T30, Jittered10(1), 0.01), "low latency: midpoint as soon as ready");
        require(near(p.RealDelayMs(), T30 / 2, 0.01), "low latency RealDelayMs");
    }

    // 60 -> 120 on a fast GPU: half interval 8.3 ms, 5 ms inference fits.
    {
        FramePacer p;
        const auto t = Simulate(p, T60, 61, Fast5);
        for (size_t i = 21; i + 1 < t.size(); ++i)
            require(near(t[i + 1] - t[i], T60 / 2, 0.5), "60 -> 120 smooth spacing");
        require(p.LateMidpoints() == 0, "5 ms is in time at 120");
    }

    // Too slow: a midpoint later than 90% of the half interval is dropped.
    {
        FramePacer p;
        p.OnPicture(0.0, T30);
        p.OnPicture(T30, T30);
        require(p.PlanMidpoint(T30 + 16.0) < 0, "16 ms at 30 fps is too late (budget 15 ms)");
        require(p.LateMidpoints() == 1 && !p.PendingMid() && !p.PendingReal(), "late counted, nothing pending");
        p.OnPicture(2 * T30, T30);
        require(p.PlanMidpoint(2 * T30 + 14.0) > 0, "14 ms is still in time");
        FramePacer q;
        q.OnPicture(0.0, T60);
        require(q.PlanMidpoint(8.0) < 0, "8 ms is too late at 60 -> 120 (budget 7.5 ms)");
    }

    // Next picture arrives while the midpoint is still waiting: it is
    // dropped and the real frame is shown at once (latest-frame policy).
    {
        FramePacer p;
        p.OnPicture(0.0, T30);
        p.PlanMidpoint(10.0);
        require(p.PendingMid(), "mid pending");
        const auto a = p.OnPicture(T30, T30);
        require(a.midDropped && a.presentRealNow && p.DroppedMidpoints() == 1, "pending mid dropped, real flushed");
        require(!p.PendingMid() && !p.PendingReal() && p.NextDueMs() < 0, "nothing pending after the flush");
    }

    // Next picture arrives while the real frame is pending: show it now.
    {
        FramePacer p;
        p.OnPicture(0.0, T30);
        p.MidPresented(p.PlanMidpoint(10.0));
        require(p.PendingReal(), "real pending");
        const auto a = p.OnPicture(T30, T30);
        require(a.presentRealNow && !a.midDropped, "pending real flushed");
    }

    // Minimum gap: even with near-zero inference, two presents never land
    // closer than 3 ms.
    {
        PacerConfig c; c.mode = PacingMode::LowLatency;
        FramePacer p(c);
        p.OnPicture(0.0, T30);
        p.OtherPresented(0.0);
        const double due = p.PlanMidpoint(0.5);
        require(due >= 3.0, "midpoint at least 3 ms after the previous present");
    }

    // Early timer wake: nothing due yet, NextDueMs says when to re-arm.
    {
        FramePacer p;
        p.OnPicture(0.0, T30);
        const double due = p.PlanMidpoint(5.0);
        require(p.DueAt(due - 2.0) == FramePacer::Due::None && near(p.NextDueMs(), due), "re-arm on early wake");
        p.CancelPending();
        require(p.NextDueMs() < 0, "cancel clears pending presents");
    }
}

static void SidecarTests() {
    // Format 1: the first exporter (RIFE 4.26, one fixed size, t baked in).
    {
        const std::string good = R"({
  "model": "rife-v4.26", "timestep": 0.5, "scale": 1.0, "capture": [2560, 1440],
  "padded": [2560, 1472], "precision": "fp16", "inputs": ["img0", "img1"], "output": "mid" })";
        ModelInfo m;
        require(ParseModelInfo(good, m).empty(), "format 1 parses");
        require(m.format == 1 && !m.dynamic && m.paddedH == 1472 && m.captureW == 2560 && m.Half(), "format 1 fields");
        require(m.padMultiple == 64 && m.timestepInput.empty() && m.displayName == "RIFE 4.26", "format 1 defaults");
        require(CheckModelFits(m, 2560, 1440).empty(), "fits its own size");
        require(CheckModelFits(m, 1920, 1080).find("1920") != std::string::npos, "size mismatch explained");
        int pw = 0, ph = 0;
        PaddedSize(m, 2560, 1440, pw, ph);
        require(pw == 2560 && ph == 1472, "fixed padded size");

        std::string test = good;
        test.replace(test.find("rife-v4.26"), 10, "untrained-test-only");
        require(ParseModelInfo(test, m).find("random-weights") != std::string::npos, "test weights refused");
        std::string other = good;
        other.replace(other.find("rife-v4.26"), 10, "rife-v4.22");
        require(!ParseModelInfo(other, m).empty(), "format 1 is RIFE 4.26 only");
        std::string badPad = good;
        badPad.replace(badPad.find("1472"), 4, "1440");
        require(!ParseModelInfo(badPad, m).empty(), "unpadded size refused");
    }

    // Format 2: any RIFE 4.x, dynamic size, timestep input. Extra keys from
    // the models pack (nested arrays/objects, even a nested "model") are
    // ignored.
    {
        const std::string v2 = R"({
  "format": 2,
  "kind": "framegen",
  "source": {"model": "something-else", "url": "https://example.invalid/a,b}"},
  "default_for": ["rtx20", "gtx16"],
  "model": "rife-v4.25-lite",
  "architecture": "4.25-lite",
  "display_name": "RIFE 4.25 Lite",
  "precision": "fp16",
  "scale": 1.0,
  "dynamic": true,
  "pad_multiple": 128,
  "timestep_input": "timestep",
  "inputs": ["img0", "img1", "timestep"],
  "output": "mid",
  "license": "MIT \"Practical-RIFE\"",
  "checkpoint_sha256": null
})";
        ModelInfo m;
        require(ParseModelInfo(v2, m).empty(), "format 2 parses");
        require(m.format == 2 && m.dynamic && m.model == "rife-v4.25-lite" && m.padMultiple == 128, "format 2 fields");
        require(m.timestepInput == "timestep" && m.displayName == "RIFE 4.25 Lite" && m.Half(), "format 2 extras");
        int pw = 0, ph = 0;
        PaddedSize(m, 1920, 1080, pw, ph);
        require(pw == 1920 && ph == 1152, "1080p pads to 1152 rows at 128");
        PaddedSize(m, 2560, 1440, pw, ph);
        require(pw == 2560 && ph == 1536, "1440p pads to 1536 rows at 128");
        require(CheckModelFits(m, 1920, 1080).empty() && CheckModelFits(m, 3840, 2160).empty(), "any size fits");
        require(!CheckModelFits(m, 32, 32).empty(), "tiny capture refused");
        require(Describe(m) == "RIFE 4.25 Lite, FP16, flow 1.0", "description line");

        auto with = [&](const std::string& from, const std::string& to) {
            std::string s = v2;
            s.replace(s.find(from), from.size(), to);
            return s;
        };
        require(ParseModelInfo(with("\"display_name\": \"RIFE 4.25 Lite\",", ""), m).empty() &&
                m.displayName == "RIFE 4.25 Lite", "display name derived from the id");
        require(ParseModelInfo(with("rife-v4.25-lite", "rife-v4.26-heavy"), m).empty(), "4.26 heavy accepted");
        require(ParseModelInfo(with("rife-v4.25-lite", "rife-v4.22"), m).empty(), "4.22 accepted");
        require(!ParseModelInfo(with("rife-v4.25-lite", "nire-sr1"), m).empty(), "not RIFE refused");
        require(!ParseModelInfo(with("rife-v4.25-lite", "rife-v5.0"), m).empty(), "RIFE 5 refused");
        require(!ParseModelInfo(with("rife-v4.25-lite", "rife-v4."), m).empty(), "malformed id refused");
        require(!ParseModelInfo(with("rife-v4.25-lite", "rife-v4.25-tiny"), m).empty(), "unknown suffix refused");
        require(ParseModelInfo(with("\"format\": 2", "\"format\": 3"), m).find("Update DirectView") != std::string::npos,
                "newer format asks for an update");
        require(!ParseModelInfo(with("\"pad_multiple\": 128", "\"pad_multiple\": 100"), m).empty(), "odd pad refused");
        require(!ParseModelInfo(with("\"timestep_input\": \"timestep\",", ""), m).empty(),
                "no timestep input and no baked t = 0.5 refused");
        require(ParseModelInfo(with("\"timestep_input\": \"timestep\",", "\"timestep\": 0.5,"), m).empty() &&
                m.timestepInput.empty(), "baked t = 0.5 accepted");
        require(!ParseModelInfo(with("\"scale\": 1.0", "\"scale\": 0.7"), m).empty(), "odd flow scale refused");
        require(!ParseModelInfo(v2.substr(0, v2.size() / 2), m).empty(), "truncated JSON refused");
        require(!ParseModelInfo("not json", m).empty(), "garbage refused");
        require(!ParseModelInfo("[1, 2]", m).empty(), "non-object refused");
        require(ParseModelInfo(with("\"display_name\": \"RIFE 4.25 Lite\"", "\"display_name\": \"RIFE \\u00e9\""), m).empty() &&
                m.displayName == "RIFE \xC3\xA9", "unicode escapes decode (were '?' before)");
        require(!ParseModelInfo(with("\"timestep_input\": \"timestep\"", "\"timestep_input\": 5"), m).empty(),
                "non-string timestep input refused");
        require(ParseModelInfo(with("\"timestep_input\": \"timestep\",", "\"timestep_input\": null, \"timestep\": 0.5,"), m)
                        .empty() && m.timestepInput.empty(), "null timestep input = baked t");
        require(!ParseModelInfo(with("\"timestep_input\": \"timestep\",", "\"timestep\": \"0.5\","), m).empty(),
                "string timestep refused");
        require(!ParseModelInfo(with("\"pad_multiple\": 128", "\"pad_multiple\": 128.5"), m).empty(), "fractional pad refused");
        require(!ParseModelInfo(with("\"scale\": 1.0", "\"scale\": \"1.0\""), m).empty(), "string scale refused");
        require(!ParseModelInfo(with("\"precision\": \"fp16\"", "\"precision\": 16"), m).empty(), "numeric precision refused");
        require(!ParseModelInfo(with("\"dynamic\": true", "\"dynamic\": false"), m).empty(),
                "fixed-size export without its sizes refused");
        require(ParseModelInfo(with("\"dynamic\": true", "\"dynamic\": false, \"capture\": [1920, 1080], \"padded\": [1920, 1152]"),
                               m).empty() && !m.dynamic && m.paddedH == 1152, "format 2 fixed-size export");
        require(!ParseModelInfo(with("\"dynamic\": true", "\"dynamic\": false, \"capture\": [1920.5, 1080], \"padded\": [1920, 1152]"),
                                m).empty(), "fractional capture size refused");
    }

    // Every sidecar in the shipped models pack loads.
#ifdef DV_SOURCE_DIR
    {
        int count = 0;
        for (const auto& e : std::filesystem::directory_iterator(std::filesystem::path(DV_SOURCE_DIR) / "models" / "rife")) {
            const std::string name = e.path().filename().string();
            if (name.size() < 10 || name.compare(name.size() - 10, 10, ".onnx.json") != 0) continue;
            std::ifstream in(e.path(), std::ios::binary);
            std::stringstream ss;
            ss << in.rdbuf();
            ModelInfo m;
            const std::string why = ParseModelInfo(ss.str(), m);
            if (!why.empty()) std::fprintf(stderr, "%s: %s\n", name.c_str(), why.c_str());
            require(why.empty() && m.format == 2 && m.dynamic, "shipped RIFE sidecar loads");
            ++count;
        }
        require(count > 0, "found the shipped RIFE sidecars");
    }
#endif
}

// Inference on the worker thread: a midpoint that misses its deadline.
static void AsyncPacerTests() {
    FramePacer p;
    const double interval = 1000.0 / 30.0, half = interval / 2;
    p.OnPicture(0.0, interval);
    p.OtherPresented(0.0);
    p.OnPicture(interval, interval);
    require(near(p.MidpointDeadlineMs(), interval + 0.9 * half, 1e-9), "deadline = arrival + 90% of the half interval");
    // Ready just before the deadline: shown.
    require(p.PlanMidpoint(p.MidpointDeadlineMs() - 0.1) >= 0, "a midpoint ready before its deadline is shown");
    p.MidPresented(p.MidpointDeadlineMs());
    p.RealPresented(interval + half + 5);
    require(p.LateMidpoints() == 0, "nothing late yet");

    // Still computing when the deadline passes: abandoned, counted late, and
    // Smooth's delay learns that inference is slow (capped at the budget).
    p.OnPicture(2 * interval, interval);
    p.MidpointAbandoned(2 * interval + 0.9 * half + 0.5);
    require(p.LateMidpoints() == 1, "an abandoned midpoint counts as late");
    require(!p.PendingMid() && !p.PendingReal(), "abandoning leaves nothing pending");
    require(p.RealDelayMs() <= 0.9 * half + half + 1e-9, "real frames never wait past the budget");
    // The next picture still pairs and plans normally.
    const auto a = p.OnPicture(3 * interval, interval);
    require(!a.presentRealNow && !a.midDropped, "the abandoned picture was already shown");
    require(p.PlanMidpoint(3 * interval + 5) >= 3 * interval + 5, "the next midpoint plans normally");

    // Abandoned before even reaching the budget (the next picture came
    // first): the sample is at least the budget.
    FramePacer q;
    q.OnPicture(0.0, interval);
    q.MidpointAbandoned(2.0);
    require(q.LateMidpoints() == 1 && near(q.RealDelayMs(), 0.9 * half + half, 1e-9),
            "an early abandon still teaches Smooth that inference missed the budget");
}

static void SlotTrackerTests() {
    SlotTracker t(3);
    require(t.Count() == 3 && t.IsFree(0, 0) && t.IsFree(2, 0), "all slots start free");
    require(!t.IsFree(-1, 0) && !t.IsFree(3, 100), "out-of-range slots are never free");
    t.Use(0, 5);
    t.Use(1, 5);
    require(!t.IsFree(0, 4) && t.IsFree(0, 5) && t.IsFree(0, 9), "free once its job finished");
    require(t.Pick(4) == 2, "busy slots are skipped");
    require(t.Pick(4, 2) == -1, "no slot when the only free one must be kept");
    t.Use(2, 7);
    require(t.Pick(6) == 0 || t.Pick(6) == 1, "a slot whose job finished");
    t.Use(0, 3); // an older job never lowers the mark
    require(!t.IsFree(0, 4), "Use keeps the newest job");
    require(t.Pick(9, 0) == 1, "oldest free slot, skipping the kept one");
    t.Use(1, 8);
    require(t.Pick(9) == 0, "prefers the slot used longest ago");
    t.Resize(2);
    require(t.Count() == 2 && t.IsFree(0, 0) && t.IsFree(1, 0), "resize frees everything");
}

static void AsyncWorkerTests() {
    using namespace std::chrono_literals;
    {
        std::atomic<int> notified{0}, initRan{0};
        AsyncWorker<int, int> w([&] { initRan = 1; }, [](const int& x) { return x * 10; }, [&] { ++notified; });
        require(w.Idle(), "a new worker is idle");
        const auto id1 = w.Submit(1), id2 = w.Submit(2), id3 = w.Submit(3);
        require(id1 == 1 && id2 == 2 && id3 == 3, "ids count up from 1");
        require(w.WaitIdle(2000ms), "jobs finish");
        require(w.Idle() && w.Completed() == 3 && initRan == 1, "idle after the last job; init ran");
        AsyncWorker<int, int>::Done d;
        for (int i = 1; i <= 3; ++i) {
            require(w.Poll(d), "every job reports a result");
            require(d.id == static_cast<std::uint64_t>(i) && d.result == i * 10, "results come back in order");
        }
        require(!w.Poll(d), "no extra results");
        require(notified == 3, "notify ran once per job");
    }
    {
        // A job that throws still finishes (default result) and the worker carries on.
        AsyncWorker<int, int> w(nullptr, [](const int& x) -> int {
            if (x < 0) throw std::runtime_error("boom");
            return x;
        }, nullptr);
        w.Submit(-1);
        w.Submit(4);
        require(w.WaitIdle(2000ms), "jobs finish after a throw");
        AsyncWorker<int, int>::Done d;
        require(w.Poll(d) && d.id == 1 && d.result == 0, "a throwing job gives a default result");
        require(w.Poll(d) && d.id == 2 && d.result == 4, "the next job runs normally");
    }
    {
        // A job that never returns in time (hung GPU): WaitIdle and Shutdown
        // time out instead of hanging, and the detached thread exits cleanly
        // once the job does return.
        auto release = std::make_shared<std::atomic<bool>>(false);
        auto exited = std::make_shared<std::atomic<bool>>(false);
        {
            AsyncWorker<int, int> w(nullptr, [release](const int& x) {
                while (!*release) std::this_thread::sleep_for(1ms);
                return x;
            }, [exited] { *exited = true; });
            w.Submit(1);
            w.Submit(2); // queued behind the hung one: dropped on shutdown
            require(!w.WaitIdle(30ms), "WaitIdle times out on a hung job");
            require(w.Completed() == 0, "nothing finished");
            require(!w.Shutdown(30ms), "Shutdown reports the hung job");
            require(w.Shutdown(30ms), "a second Shutdown is a no-op");
        } // destructor: thread already detached
        *release = true;
        for (int i = 0; i < 2000 && !*exited; ++i) std::this_thread::sleep_for(1ms);
        require(*exited, "the detached job finished into its own state");
    }
    {
        // Shutdown while idle joins at once; queued work is dropped.
        AsyncWorker<int, int> w(nullptr, [](const int& x) { return x; }, nullptr);
        require(w.Shutdown(1000ms), "an idle worker stops at once");
    }
}

int main() {
    CadenceTests();
    PhaseTests();
    PacerTests();
    AsyncPacerTests();
    SlotTrackerTests();
    AsyncWorkerTests();
    SidecarTests();
    std::puts("RIFE pacing and model tests passed");
}
