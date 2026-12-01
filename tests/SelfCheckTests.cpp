// Offline checks for the GPU self-check's portable part
// (src/experimental/selfcheck/SelfCheckReport.h): statistics, budgets, which
// models it tests on each GPU class (against the shipped models/manifest.json)
// and the report text. No GPU needed.
#include "experimental/selfcheck/SelfCheckReport.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static int failures = 0;
static void Check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}
static bool Near(double a, double b) { return std::fabs(a - b) < 1e-9; }
static bool Has(const std::string& text, const std::string& what) { return text.find(what) != std::string::npos; }

int main() {
    using namespace selfcheck;

    // --- Statistics: nearest-rank percentiles.
    std::vector<double> ms;
    for (int i = 100; i >= 1; --i) ms.push_back(i); // 1..100, unsorted on purpose
    Stats s = Summarize(ms);
    Check(s.count == 100 && Near(s.min, 1) && Near(s.max, 100), "min / max / count");
    Check(Near(s.median, 50) && Near(s.p90, 90) && Near(s.p95, 95) && Near(s.p99, 99), "percentiles of 1..100");
    Check(Near(s.mean, 50.5), "mean of 1..100");
    Check(Near(Summarize({7.0}).p99, 7.0) && Near(Summarize({7.0}).median, 7.0), "one sample");
    Check(Summarize({}).count == 0, "no samples");
    Check(Near(ShareOver(ms, 90), 0.10) && Near(ShareOver(ms, 100), 0.0) && Near(ShareOver({}, 1), 0.0), "share over a limit");

    // --- Budgets: NIRE per captured frame (P95), RIFE 90% of half the input interval (P90, RifePacer).
    auto nb = BudgetsFor(Kind::Upscaler);
    Check(nb.size() == 2 && std::fabs(nb[0].ms - 16.667) < 0.01 && std::fabs(nb[1].ms - 33.333) < 0.01, "NIRE budgets");
    auto rb = BudgetsFor(Kind::FrameGen);
    Check(rb.size() == 2 && Near(rb[0].ms, 15.0) && Near(rb[1].ms, 7.5) && Near(rb[0].percentile, 0.9), "RIFE budgets");

    Result fast;
    fast.test.kind = Kind::FrameGen;
    fast.ran = true;
    for (int i = 0; i < 100; ++i) fast.samples.push_back(i < 95 ? 6.0 : 9.0); // 5% of runs at 9 ms
    fast.stats = Summarize(fast.samples);
    Check(Has(BudgetVerdict(fast, rb[0]), "OK (P90 6.00 of 15.0 ms"), "fits 30 -> 60");
    const std::string v120 = BudgetVerdict(fast, rb[1]);
    Check(Has(v120, "OK (P90 6.00 of 7.5 ms") && Has(v120, "5% of runs over"), "fits 60 -> 120 with a few late runs");
    Result slow = fast;
    slow.samples.assign(100, 20.0);
    slow.stats = Summarize(slow.samples);
    Check(Has(BudgetVerdict(slow, rb[0]), "too slow (P90 20.00 of 15.0 ms, 100% of runs over"), "too slow verdict");

    // --- Sizes.
    int w = 0, h = 0;
    Check(ParseSize("2560x1440", w, h) && w == 2560 && h == 1440, "parse 2560x1440");
    Check(ParseSize("1920X1080", w, h) && w == 1920, "parse with capital X");
    Check(!ParseSize("1920", w, h) && !ParseSize("x1080", w, h) && !ParseSize("19a0x1080", w, h), "reject junk");
    Check(!ParseSize("32x32", w, h) && !ParseSize("99999x1080", w, h), "reject sizes out of range");

    // --- Plan against the shipped manifest: what the RTX 2070 Super (light) gets.
    const std::vector<std::filesystem::path> dirs = {std::filesystem::path(DV_SOURCE_DIR) / "models"};
    const modelcat::GpuDesc rtx2070s{"NVIDIA GeForce RTX 2070 SUPER", 7, 5, 40, 8ull << 30};
    auto plan = PlanDefaults(dirs, rtx2070s);
    Check(plan.size() == 5, "five default tests");
    auto file = [&](std::size_t i) { return modelcat::PathText(plan[i].model.filename()); };
    Check(plan.size() == 5 && file(0) == "nire_small_x2.onnx" && file(1) == "nire_small_x2.onnx",
          "light: NIRE small at 1080p and 1440p");
    Check(plan.size() == 5 && file(2) == "rife_v4.25-lite_s1.0_fp16.onnx" && file(3) == file(2) && file(4) == file(2),
          "light: RIFE 4.25 lite at 1080p, 1440p and 4K");
    Check(plan.size() == 5 && plan[0].modelName == "NIRE small x2" && plan[2].modelName == "RIFE 4.25 lite",
          "display names from the manifest");
    Check(plan.size() == 5 && Has(plan[0].reason, "light"), "reason names the class");
    Check(plan.size() == 5 && plan[4].kind == Kind::FrameGen && plan[4].frameW == 3840, "RIFE 4K case");

    // Heavy card: NIRE base, RIFE 4.25 heavy at 1080p, 4.25 above.
    const modelcat::GpuDesc rtx4090{"NVIDIA GeForce RTX 4090", 8, 9, 128, 24ull << 30};
    plan = PlanDefaults(dirs, rtx4090);
    Check(plan.size() == 5 && file(0) == "nire_base_x2.onnx" && file(1) == "nire_base_x2.onnx", "heavy: NIRE base");
    Check(plan.size() == 5 && file(2) == "rife_v4.25-heavy_s1.0_fp16.onnx" && file(3) == "rife_v4.25_s1.0_fp16.onnx",
          "heavy: RIFE heavy at 1080p, 4.25 at 1440p");

    // Unsupported GPU: every case has no model and says why.
    plan = PlanDefaults(dirs, {"NVIDIA GeForce GTX 1080", 6, 1, 20, 8ull << 30});
    Check(plan.size() == 5 && plan[0].model.empty() && Has(plan[0].reason, "Turing"), "Pascal: nothing to run, with the reason");

    // --all-models: every other listed model, once per size, defaults already covered are skipped.
    plan = PlanDefaults(dirs, rtx2070s);
    auto extra = PlanAllModels(dirs, 1920, 1080, plan);
    std::size_t upscalers = 0, framegen = 0;
    bool dup = false;
    for (const auto& c : extra) {
        (c.kind == Kind::Upscaler ? upscalers : framegen)++;
        dup |= modelcat::PathText(c.model.filename()) == "nire_small_x2.onnx";
        dup |= modelcat::PathText(c.model.filename()) == "rife_v4.25-lite_s1.0_fp16.onnx";
    }
    Check(!dup, "--all-models skips what the defaults already ran at that size");
    Check(upscalers == 5 && framegen == 10, "--all-models lists the other 5 upscalers and 10 RIFE models");
    Check(!extra.empty() && !extra[0].isDefault && extra[0].frameW == 1920, "extras are marked and sized");
    Check(PlanAllModels(dirs, 2560, 1440, plan).size() == 15, "1440p: the defaults ran there too");
    Check(PlanAllModels(dirs, 1280, 720, plan).size() == 17, "at a size the defaults did not run, all 17 models");

    // --- Report text.
    Report rep;
    rep.environment = {{"GPU", "NVIDIA GeForce RTX 2070 SUPER"}, {"TensorRT", "11.5.0"}};
    plan = PlanDefaults(dirs, rtx2070s);
    for (std::size_t i = 0; i < plan.size(); ++i) {
        Result r;
        r.test = plan[i];
        if (i == 3) { r.error = "TensorRT engine build failed. out of memory"; rep.results.push_back(r); continue; }
        r.ran = true;
        r.tensorW = plan[i].frameW;
        r.tensorH = plan[i].frameH;
        r.outW = r.tensorW * (plan[i].kind == Kind::Upscaler ? 2 : 1);
        r.outH = r.tensorH * (plan[i].kind == Kind::Upscaler ? 2 : 1);
        r.precision = "FP16";
        r.enginePath = "C:\\engines\\x.engine";
        r.built = i == 0;
        r.buildSeconds = 84.2;
        r.sanity = "matches the input";
        r.samples.assign(50, 4.0 + static_cast<double>(i));
        r.stats = Summarize(r.samples);
        rep.results.push_back(r);
    }
    rep.log = "12:00:00 INFO trt TensorRT headers 11.5.0";
    const std::string text = FormatReport(rep);
    Check(Has(text, "report version 1"), "report version");
    Check(Has(text, "GPU       NVIDIA GeForce RTX 2070 SUPER"), "environment block lines up");
    Check(Has(text, "Result: 4 of 5 tests ran, 1 failed"), "summary counts the failure");
    Check(Has(text, "FAILED     TensorRT engine build failed. out of memory"), "failure reason in the details");
    Check(Has(text, "84 s") && Has(text, "cached"), "build time and cached engines in the table");
    Check(Has(text, "NIRE + RIFE on a 1080p capture: P90 4.00 + 8.00 = 12.00 ms"), "both stages at 1080p");
    Check(Has(text, "NIRE + RIFE on a 1440p capture: P90 5.00 + 8.00 = 13.00 ms"), "both stages at 1440p");
    Check(Has(text, "Log of this run") && Has(text, "TensorRT headers 11.5.0"), "log appended");
    Check(Has(text, "30 -> 60 fps"), "RIFE budgets in the report");

    Result bad = rep.results[0];
    bad.sanityOk = false;
    bad.sanity = "output differs from the input by 0.31 on average";
    rep.results[0] = bad;
    Check(Has(FormatSummary(rep), "some output looked wrong"), "a bad output is called out");

    Report empty;
    empty.warnings.push_back("No NVIDIA GPU found");
    const std::string none = FormatReport(empty);
    Check(Has(none, "nothing could be tested") && Has(none, "Warning: No NVIDIA GPU found"), "no GPU: says so");

    if (failures == 0) std::printf("All self-check tests passed.\n");
    return failures == 0 ? 0 : 1;
}
