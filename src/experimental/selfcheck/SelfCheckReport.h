#pragma once
// GPU self-check (PS5DirectView-SelfCheck.exe): which tests to run, the
// numbers worked out from the timings, and the text report the user sends
// back. Portable and dependency-free (no CUDA or TensorRT), so it is
// unit-tested on every platform (tests/SelfCheckTests.cpp). The GPU side
// (building engines, timing them) is GpuSelfCheck.cpp. docs/GPU-SELF-CHECK.md
// explains the report.

#include "experimental/ModelCatalog.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace selfcheck {

// Bumped when the report layout changes, so old and new reports can be told apart.
constexpr int kReportVersion = 1;

// ------------------------------------------------------------------ statistics

struct Stats {
    int count = 0;
    double min = 0, mean = 0, median = 0, p90 = 0, p95 = 0, p99 = 0, max = 0;
};

// Nearest-rank percentile of already sorted samples; p in (0, 1].
inline double Percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    const auto n = sorted.size();
    auto rank = static_cast<std::size_t>(std::ceil(p * static_cast<double>(n)));
    rank = std::clamp<std::size_t>(rank, 1, n);
    return sorted[rank - 1];
}

inline Stats Summarize(std::vector<double> ms) {
    Stats s;
    if (ms.empty()) return s;
    std::sort(ms.begin(), ms.end());
    s.count = static_cast<int>(ms.size());
    s.min = ms.front();
    s.max = ms.back();
    double sum = 0;
    for (double v : ms) sum += v;
    s.mean = sum / static_cast<double>(ms.size());
    s.median = Percentile(ms, 0.5);
    s.p90 = Percentile(ms, 0.9);
    s.p95 = Percentile(ms, 0.95);
    s.p99 = Percentile(ms, 0.99);
    return s;
}

// Share of samples above `limitMs` (0..1).
inline double ShareOver(const std::vector<double>& ms, double limitMs) {
    if (ms.empty()) return 0.0;
    const auto over = std::count_if(ms.begin(), ms.end(), [&](double v) { return v > limitMs; });
    return static_cast<double>(over) / static_cast<double>(ms.size());
}

// ------------------------------------------------------------------ budgets

enum class Kind { Upscaler, FrameGen };

inline const char* KindKey(Kind k) { return k == Kind::Upscaler ? "upscaler" : "framegen"; }
inline const char* StageName(Kind k) { return k == Kind::Upscaler ? "NIRE" : "RIFE"; }

// What one stage time is compared with.
//  * NIRE runs once per captured frame and is never queued: a frame that takes
//    longer than the frame interval makes DirectView show the previous output
//    again. Compared on P95.
//  * RIFE shows a generated midpoint only while it is ready within 90% of half
//    the input interval (RifePacer.h, maxInferenceShare): 15.0 ms at 30 -> 60,
//    7.5 ms at 60 -> 120. The pacer uses P90, so this does too.
struct Budget {
    std::string label;  // "60 fps capture", "30 -> 60 fps"
    double ms = 0;
    double percentile = 0.95; // which statistic is compared
};

inline std::vector<Budget> BudgetsFor(Kind k) {
    if (k == Kind::Upscaler) return {{"60 fps capture", 1000.0 / 60.0, 0.95}, {"30 fps capture", 1000.0 / 30.0, 0.95}};
    return {{"30 -> 60 fps", 0.9 * 1000.0 / 30.0 / 2.0, 0.90}, {"60 -> 120 fps", 0.9 * 1000.0 / 60.0 / 2.0, 0.90}};
}

inline double StatAt(const Stats& s, double percentile) {
    if (percentile >= 0.99) return s.p99;
    if (percentile >= 0.95) return s.p95;
    if (percentile >= 0.90) return s.p90;
    return s.median;
}
inline const char* StatName(double percentile) {
    return percentile >= 0.99 ? "P99" : percentile >= 0.95 ? "P95" : percentile >= 0.90 ? "P90" : "median";
}

// ------------------------------------------------------------------ plan

struct Case {
    Kind kind = Kind::Upscaler;
    std::string label;            // "NIRE, 1440p capture"
    int frameW = 0, frameH = 0;   // capture size (NIRE) or the frame RIFE gets
    std::filesystem::path model;  // absolute; empty = nothing to run (see `reason`)
    std::string modelName;        // display name from the manifest
    std::string reason;           // why this model, or why there is none
    bool isDefault = true;        // false: an extra model (--all-models)
};

// The sizes DirectView's defaults are checked at. NIRE sees the capture; RIFE
// sees the capture, or NIRE's 3840x2160 output when both are on.
struct PlannedSize {
    Kind kind;
    int w, h;
    const char* label;
};
inline const std::vector<PlannedSize>& DefaultSizes() {
    static const std::vector<PlannedSize> sizes = {
        {Kind::Upscaler, 1920, 1080, "NIRE, 1080p capture"},
        {Kind::Upscaler, 2560, 1440, "NIRE, 1440p capture"},
        {Kind::FrameGen, 1920, 1080, "RIFE, 1080p frames (NIRE off)"},
        {Kind::FrameGen, 2560, 1440, "RIFE, 1440p frames (NIRE off)"},
        {Kind::FrameGen, 3840, 2160, "RIFE, 4K frames (after NIRE)"},
    };
    return sizes;
}

// The default model for every planned size, as DirectView would pick it on this
// GPU (same manifests, same rules). A size without a default becomes a case
// with an empty model and the reason.
inline std::vector<Case> PlanDefaults(const std::vector<std::filesystem::path>& dirs, const modelcat::GpuDesc& gpu) {
    std::vector<Case> cases;
    for (const PlannedSize& s : DefaultSizes()) {
        Case c;
        c.kind = s.kind;
        c.label = s.label;
        c.frameW = s.w;
        c.frameH = s.h;
        std::string why, reason, name;
        c.model = modelcat::FindDefaultModel(dirs, KindKey(s.kind), gpu, s.w, s.h, why, &reason, &name);
        c.modelName = name;
        c.reason = c.model.empty() ? why : reason;
        cases.push_back(std::move(c));
    }
    return cases;
}

// Every model listed in the first readable manifest (defaults and extras), at
// one size, minus the ones `already` covers at that size. For --all-models.
inline std::vector<Case> PlanAllModels(const std::vector<std::filesystem::path>& dirs, int w, int h,
                                       const std::vector<Case>& already) {
    std::vector<Case> cases;
    for (const auto& dir : dirs) {
        std::error_code ec;
        const auto path = dir / "manifest.json";
        if (!std::filesystem::exists(path, ec)) continue;
        std::ifstream in(path, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        modelcat::Manifest m;
        std::string err;
        if (!modelcat::ParseManifest(ss.str(), m, err)) continue;
        for (const auto& info : m.models) {
            Case c;
            if (info.kind == "upscaler") c.kind = Kind::Upscaler;
            else if (info.kind == "framegen") c.kind = Kind::FrameGen;
            else continue;
            c.model = (dir / std::filesystem::path(info.file)).lexically_normal();
            if (!std::filesystem::is_regular_file(c.model, ec)) continue;
            const bool covered = std::any_of(already.begin(), already.end(), [&](const Case& a) {
                return a.model == c.model && a.frameW == w && a.frameH == h;
            });
            if (covered) continue;
            c.frameW = w;
            c.frameH = h;
            c.modelName = info.name.empty() ? modelcat::PathText(c.model.filename()) : info.name;
            c.label = std::string(StageName(c.kind)) + ": " + c.modelName + ", " + std::to_string(w) + "x" +
                      std::to_string(h) + (c.kind == Kind::Upscaler ? " capture" : " frames");
            c.reason = "extra model, run because of --all-models";
            c.isDefault = false;
            cases.push_back(std::move(c));
        }
        break; // the first readable manifest only, like DirectView
    }
    return cases;
}

// ------------------------------------------------------------------ results

struct Result {
    Case test;
    bool ran = false;               // timed successfully
    std::string error;              // why it failed (empty = no failure)
    int tensorW = 0, tensorH = 0;   // the engine's input size (padded frame)
    int outW = 0, outH = 0;         // the engine's output size
    std::string precision;          // "FP16" / "FP32"
    std::string enginePath;         // UTF-8
    bool built = false;             // built in this run (else loaded from the cache)
    double buildSeconds = 0;
    double loadSeconds = 0;
    std::uint64_t engineBytes = 0;
    double vramMB = -1;             // GPU memory taken while loaded (engine, activations, I/O); -1 = unknown
    bool sanityOk = true;
    std::string sanity;             // what the output check found
    std::vector<double> samples;    // per-run GPU time, ms
    Stats stats;
    double backToBackMs = 0;        // average when runs are queued without waiting
    std::string gpuState;           // clocks / temperature / power during the timed runs
    std::vector<std::string> notes;
};

// One run of the self-check.
struct Report {
    std::vector<std::pair<std::string, std::string>> environment; // "GPU" -> "..."
    std::vector<std::string> warnings;                             // shown near the top
    std::vector<Result> results;
    std::string reportPath;
    std::string log; // this run's DirectView log, appended at the end
};

namespace detail {
inline std::string Fixed(double v, int decimals) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.*f", decimals, v);
    return buf;
}
inline std::string Pad(std::string s, std::size_t width) {
    if (s.size() < width) s.append(width - s.size(), ' ');
    return s;
}
inline std::string Ms(double v) { return Fixed(v, v < 10 ? 2 : 1) + " ms"; }
inline std::string Size(int w, int h) { return std::to_string(w) + "x" + std::to_string(h); }
} // namespace detail

// "OK (P95 5.31 of 16.7 ms)" / "too slow (P90 18.2 of 15.0 ms, 64% late)".
inline std::string BudgetVerdict(const Result& r, const Budget& b) {
    using namespace detail;
    const double v = StatAt(r.stats, b.percentile);
    std::string s = v <= b.ms ? "OK" : "too slow";
    s += " (" + std::string(StatName(b.percentile)) + " " + Fixed(v, 2) + " of " + Fixed(b.ms, 1) + " ms";
    const double over = ShareOver(r.samples, b.ms);
    if (over > 0) s += ", " + Fixed(over * 100.0, over < 0.01 ? 1 : 0) + "% of runs over";
    return s + ")";
}

// The results of one kind at one frame size (nullptr if none ran).
inline const Result* FindRan(const std::vector<Result>& results, Kind kind, int w, int h) {
    for (const auto& r : results)
        if (r.ran && r.test.isDefault && r.test.kind == kind && r.test.frameW == w && r.test.frameH == h) return &r;
    return nullptr;
}

// Lines for "both stages at once": NIRE on the capture plus RIFE on NIRE's 4K
// output, per input frame. GPU time of the networks only.
inline std::vector<std::string> CombinedLines(const std::vector<Result>& results) {
    using namespace detail;
    std::vector<std::string> lines;
    const Result* rife4k = FindRan(results, Kind::FrameGen, 3840, 2160);
    if (!rife4k) return lines;
    for (const auto& [w, h, name] : {std::tuple<int, int, const char*>{1920, 1080, "1080p"},
                                     std::tuple<int, int, const char*>{2560, 1440, "1440p"}}) {
        const Result* nire = FindRan(results, Kind::Upscaler, w, h);
        if (!nire) continue;
        const double sum = nire->stats.p90 + rife4k->stats.p90;
        lines.push_back("NIRE + RIFE on a " + std::string(name) + " capture: P90 " + Fixed(nire->stats.p90, 2) +
                        " + " + Fixed(rife4k->stats.p90, 2) + " = " + Fixed(sum, 2) + " ms per input frame (" +
                        Fixed(1000.0 / 30.0, 1) + " ms between frames at 30 fps, " + Fixed(1000.0 / 60.0, 1) +
                        " ms at 60 fps)");
    }
    return lines;
}

inline int CountFailed(const std::vector<Result>& results) {
    return static_cast<int>(std::count_if(results.begin(), results.end(),
                                          [](const Result& r) { return !r.error.empty(); }));
}
inline int CountRan(const std::vector<Result>& results) {
    return static_cast<int>(std::count_if(results.begin(), results.end(), [](const Result& r) { return r.ran; }));
}

// The short summary: printed at the end of the console output and at the top
// of the report.
inline std::string FormatSummary(const Report& rep) {
    using namespace detail;
    std::ostringstream o;
    const int failed = CountFailed(rep.results), ran = CountRan(rep.results);
    const int total = static_cast<int>(rep.results.size());
    const bool badOutput = std::any_of(rep.results.begin(), rep.results.end(),
                                       [](const Result& r) { return r.ran && !r.sanityOk; });
    if (total == 0) o << "Result: nothing could be tested (see the warnings).\n";
    else if (failed == 0 && ran == total && !badOutput) o << "Result: all " << total << " tests built and ran.\n";
    else o << "Result: " << ran << " of " << total << " tests ran, " << failed << " failed"
           << (badOutput ? ", some output looked wrong" : "") << ". Details below.\n";
    for (const auto& w : rep.warnings) o << "Warning: " << w << "\n";
    o << "\n";
    o << Pad("Test", 34) << Pad("Model", 26) << Pad("Engine", 12) << Pad("Build", 10) << Pad("Median", 10)
      << Pad("P95", 10) << "P99\n";
    for (const auto& r : rep.results) {
        o << Pad(r.test.label, 34) << Pad(r.test.modelName.empty() ? "-" : r.test.modelName, 26);
        if (r.ran) {
            o << Pad(Size(r.tensorW, r.tensorH), 12)
              << Pad(r.built ? Fixed(r.buildSeconds, 0) + " s" : std::string("cached"), 10)
              << Pad(Ms(r.stats.median), 10) << Pad(Ms(r.stats.p95), 10) << Ms(r.stats.p99) << "\n";
        } else if (!r.error.empty()) {
            o << "FAILED (see below)\n";
        } else {
            o << "not run: " << r.test.reason << "\n";
        }
    }
    o << "\n";
    bool any = false;
    for (const auto& r : rep.results) {
        if (!r.ran) continue;
        any = true;
        o << r.test.label << ":";
        for (const auto& b : BudgetsFor(r.test.kind)) o << "\n    " << Pad(b.label, 16) << BudgetVerdict(r, b);
        if (!r.sanityOk) o << "\n    output check: " << r.sanity;
        o << "\n";
    }
    for (const auto& line : CombinedLines(rep.results)) o << line << "\n";
    if (any)
        o << "\nTimes are GPU time of the network alone, one frame at a time like DirectView runs it. Packing,\n"
             "unpacking, capture and display add a little; the stats overlay (H) in DirectView shows the whole stage.\n";
    return o.str();
}

// The full report the user sends back.
inline std::string FormatReport(const Report& rep) {
    using namespace detail;
    std::ostringstream o;
    o << "PS5 DirectView GPU self-check (report version " << kReportVersion << ")\n";
    o << "=======================================================\n\n";
    std::size_t keyWidth = 0;
    for (const auto& [k, v] : rep.environment) keyWidth = std::max(keyWidth, k.size());
    for (const auto& [k, v] : rep.environment) o << Pad(k, keyWidth + 2) << v << "\n";
    o << "\nSummary\n-------\n" << FormatSummary(rep);
    o << "\nDetails\n-------\n";
    int n = 0;
    for (const auto& r : rep.results) {
        o << "\n[" << ++n << "] " << r.test.label << "\n";
        o << "  Model      " << (r.test.model.empty() ? std::string("none") : modelcat::PathText(r.test.model)) << "\n";
        if (!r.test.reason.empty()) o << "  Why        " << r.test.reason << "\n";
        if (!r.enginePath.empty()) {
            o << "  Engine     " << r.enginePath << "\n";
            o << "             " << Size(r.tensorW, r.tensorH) << " -> " << Size(r.outW, r.outH) << ", " << r.precision;
            if (r.built) o << ", built in " << Fixed(r.buildSeconds, 1) << " s";
            else if (r.loadSeconds > 0 || r.ran) o << ", already built (cached)";
            if (r.engineBytes) o << ", " << Fixed(static_cast<double>(r.engineBytes) / (1 << 20), 1) << " MB file";
            if (r.loadSeconds > 0) o << ", loaded in " << Fixed(r.loadSeconds, 2) << " s";
            o << "\n";
        }
        if (r.vramMB >= 0) o << "  VRAM       " << Fixed(r.vramMB, 0) << " MB while loaded (engine, activations, I/O)\n";
        if (!r.sanity.empty()) o << "  Output     " << (r.sanityOk ? "OK: " : "LOOKS WRONG: ") << r.sanity << "\n";
        if (r.ran) {
            const Stats& s = r.stats;
            o << "  GPU time   " << s.count << " runs: min " << Fixed(s.min, 2) << ", median " << Fixed(s.median, 2)
              << ", mean " << Fixed(s.mean, 2) << ", P90 " << Fixed(s.p90, 2) << ", P95 " << Fixed(s.p95, 2) << ", P99 "
              << Fixed(s.p99, 2) << ", max " << Fixed(s.max, 2) << " ms\n";
            if (r.backToBackMs > 0)
                o << "             back to back (queued without waiting): " << Fixed(r.backToBackMs, 2) << " ms per run\n";
            for (const auto& b : BudgetsFor(r.test.kind)) o << "  " << Pad(b.label, 16) << " " << BudgetVerdict(r, b) << "\n";
        }
        if (!r.gpuState.empty()) o << "  GPU state  " << r.gpuState << "\n";
        for (const auto& note : r.notes) o << "  Note       " << note << "\n";
        if (!r.error.empty()) o << "  FAILED     " << r.error << "\n";
    }
    if (!rep.log.empty()) o << "\nLog of this run\n---------------\n" << rep.log << (rep.log.back() == '\n' ? "" : "\n");
    return o.str();
}

// "1920x1080" -> 1920, 1080. False on anything else.
inline bool ParseSize(const std::string& text, int& w, int& h) {
    const auto x = text.find_first_of("xX");
    if (x == std::string::npos || x == 0 || x + 1 >= text.size()) return false;
    for (std::size_t i = 0; i < text.size(); ++i)
        if (i != x && (text[i] < '0' || text[i] > '9')) return false;
    if (x > 5 || text.size() - x - 1 > 5) return false;
    w = std::stoi(text.substr(0, x));
    h = std::stoi(text.substr(x + 1));
    return w >= 64 && h >= 64 && w <= 8192 && h <= 8192;
}

} // namespace selfcheck
