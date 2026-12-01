// Offline checks for NIRE (no GPU needed): the tiling planner (its Python twin
// is tested in tools/nire/tests/test_tiling.py), the shared JSON reader, the
// model and engine sidecar readers, the engine cache names, and the unpack/resample math the CUDA kernel runs
// (NireResample.h is compiled here as plain C++).
#include "experimental/MiniJson.h"
#include "experimental/nire/NireModelInfo.h"
#include "experimental/nire/NireResample.h"
#include "experimental/nire/NireTiling.h"
#include "experimental/trt/EngineMeta.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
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

// ------------------------------------------------------------ JSON + sidecar

static void JsonTests() {
    minijson::Value v;
    std::string err;
    Check(minijson::Parse("\xEF\xBB\xBF{\"a\": [1, -2.5e1, true, null], \"b\": {\"c\": \"x\\\"y\\u00e9\\ud83d\\ude00\"},"
                          " \"a\": 7}", v, err), "JSON with BOM, nesting, escapes parses");
    Check(v.Get("a") && v.Get("a")->IsNumber() && v.Get("a")->number == 7, "duplicate key: last one wins");
    const auto* b = v.Get("b");
    Check(b && b->Get("c") && b->Get("c")->string == "x\"y\xC3\xA9\xF0\x9F\x98\x80", "string escapes and surrogate pairs");
    Check(minijson::Parse("[1.5, -0.25, 3e2]", v, err) && v.array.size() == 3 && v.array[0].number == 1.5 &&
          v.array[1].number == -0.25 && v.array[2].number == 300, "numbers (locale independent)");
    Check(!minijson::Parse("{\"a\": 1,}", v, err), "trailing comma rejected");
    Check(!minijson::Parse("{\"a\": \"open", v, err), "unterminated string rejected");
    Check(!minijson::Parse("{\"a\": 1} x", v, err), "trailing garbage rejected");
    Check(!minijson::Parse("", v, err), "empty text rejected");
    Check(minijson::Parse("{\"m\": NaN}", v, err) && v.Get("m")->IsNull(), "Python's NaN reads as null");
    std::string deep(200, '[');
    Check(!minijson::Parse(deep, v, err), "absurd nesting rejected without crashing");

    // Typed lookups shared by every sidecar reader.
    Check(minijson::Parse(R"({"s": "x", "n": 2, "f": 1.5, "big": 1e300, "z": null, "q": "3"})", v, err), "lookup sample");
    Check(v.StringOr("s") == "x" && v.StringOr("n", "fb") == "fb" && v.StringOr("missing", "fb") == "fb",
          "StringOr: strings only");
    Check(v.NumberOr("n", -1) == 2 && v.NumberOr("q", -1) == -1 && v.NumberOr("z", -1) == -1, "NumberOr: numbers only");
    int i = 42;
    Check(minijson::ToInt(v.Get("n"), i) && i == 2, "ToInt reads a whole number");
    i = 42;
    Check(!minijson::ToInt(v.Get("f"), i) && !minijson::ToInt(v.Get("big"), i) && !minijson::ToInt(v.Get("q"), i) &&
          !minijson::ToInt(v.Get("z"), i) && !minijson::ToInt(nullptr, i) && i == 42,
          "ToInt refuses fractions, huge numbers, strings, null, missing and leaves the value alone");

    // Quote() is the writer: whatever it writes reads back byte for byte.
    const std::string nasty = std::string("C:\\models\\\"x\"\n\t\x01 caf\xC3\xA9 ") + '\0' + "end";
    Check(minijson::Parse("{\"k\": " + minijson::Quote(nasty) + "}", v, err) && v.StringOr("k") == nasty,
          "Quote round-trips quotes, backslashes, control bytes, NUL and UTF-8");
}

static void EngineMetaTests() {
    dvtrt::EngineMeta m;
    m.trtMajor = 10; m.trtMinor = 13; m.trtPatch = 2; m.computeMajor = 7; m.computeMinor = 5;
    m.gpuName = "NVIDIA GeForce RTX 2070 SUPER";
    m.source = "C:\\Users\\me\\DirectView \"test\"\\models\\nire\\x2.onnx";
    dvtrt::EngineMeta back;
    Check(dvtrt::ParseEngineMeta(dvtrt::FormatEngineMeta(m), back) && back.trtMajor == 10 && back.trtMinor == 13 &&
          back.trtPatch == 2 && back.computeMajor == 7 && back.computeMinor == 5 && back.gpuName == m.gpuName &&
          back.source == m.source, "engine sidecar round-trips (Windows path with quotes)");

    // What tools/nire/nire/trt_utils.py writes (json.dumps: ASCII escapes, extra keys).
    const char* python = R"({
  "tensorrt_major": 10,
  "tensorrt_minor": 13,
  "tensorrt_patch": 0,
  "compute_major": 8,
  "compute_minor": 6,
  "gpu_name": "NVIDIA GeForce RTX 3080 \u00e9",
  "source": "D:\\nire\\exports\\sr1.onnx",
  "input_width": 1920,
  "input_height": 1080,
  "tiled": false,
  "unshuffle": 2
})";
    Check(dvtrt::ParseEngineMeta(python, back) && back.trtMinor == 13 && back.computeMajor == 8 &&
          back.gpuName == "NVIDIA GeForce RTX 3080 \xC3\xA9" && back.source == "D:\\nire\\exports\\sr1.onnx",
          "engine sidecar from the Python tool");
    Check(dvtrt::ParseEngineMeta(R"({"tensorrt_major": 10})", back) && back.trtMajor == 10 && back.trtMinor == 0 &&
          back.gpuName.empty(), "optional engine fields default");
    Check(!dvtrt::ParseEngineMeta(R"({"source": "a \"tensorrt_major\": 10"})", back),
          "a key inside a string value is not mistaken for a field");
    Check(!dvtrt::ParseEngineMeta(R"({"tensorrt_major": "10"})", back), "version must be a number");
    Check(!dvtrt::ParseEngineMeta("{oops", back) && !dvtrt::ParseEngineMeta("", back), "broken sidecar refused");
}

static void SidecarTests() {
    // What tools/nire/export_onnx.py wrote before schema 2 (NIRE's own exports).
    const char* v1 = R"({
  "model_config": {"channels": 32, "blocks": 3, "unshuffle": 2, "shuffle": 3, "arch": "nire-sr1"},
  "scale": 1.5, "precision": "fp16", "input_size": null, "input_multiple": 2,
  "receptive_radius": 18, "trained": true, "step": 2000,
  "val_metrics": {"psnr": 33.1, "scale": 99}, "onnx_check": {"max_abs": 0.004}
})";
    nire::ModelInfo m;
    Check(nire::ParseModelInfo(v1, m).empty(), "schema 1 sidecar parses");
    Check(m.scale == 1.5 && m.inputMultiple == 2 && m.receptiveRadius == 18 && m.arch == "nire-sr1" &&
          !m.bgr && m.trained && m.warnings.empty(), "schema 1 fields (nested \"scale\" ignored)");
    Check(m.InScale() == 1.0f && m.InBias() == 0.0f && m.OutScale() == 1.0f && m.OutBias() == 0.0f,
          "default conventions are NIRE's (RGB, 0..1)");

    const char* v2 = R"({"schema": 2, "kind": "upscaler", "name": "Compact x2", "scale": 2,
        "input_multiple": 4, "receptive_radius": 20, "color_order": "BGR",
        "input_range": [0, 255], "output_range": [-1, 1], "precision": "FP16", "trained": true,
        "license": "BSD-3-Clause", "source_url": "https://example.invalid/model", "default_for": ["rtx20"]})";
    Check(nire::ParseModelInfo(v2, m).empty(), "schema 2 sidecar parses (unknown fields ignored)");
    Check(m.name == "Compact x2" && m.scale == 2 && m.inputMultiple == 4 && m.bgr && m.precision == "fp16" &&
          m.license == "BSD-3-Clause", "schema 2 fields");
    // pack: 1.0 (white) -> 255; unpack: tensor -1 -> 0, +1 -> 1.
    Check(m.InScale() == 255.0f && m.InBias() == 0.0f, "0..255 input convention");
    Check(std::fabs(-1.0f * m.OutScale() + m.OutBias()) < 1e-6f && std::fabs(1.0f * m.OutScale() + m.OutBias() - 1.0f) < 1e-6f,
          "-1..1 output convention");

    // Exactly what tools/nire/import_model.py writes (null, nested objects, floats as 2.0).
    const char* imported = R"({
  "schema": 2, "kind": "upscaler", "name": "Some x2", "scale": 2.0, "input_multiple": 1,
  "receptive_radius": 3, "color_order": "bgr", "input_range": [-1.0, 1.0], "output_range": [-1.0, 1.0],
  "precision": "fp32", "trained": true, "fixed_input_size": null, "imported_from": "imp.onnx",
  "probe": {"smooth_image_psnr_db": 151.39, "receptive_field_reaches_edge": false}, "license": "MIT"
})";
    Check(nire::ParseModelInfo(imported, m).empty() && m.scale == 2 && m.inputMultiple == 1 &&
          m.receptiveRadius == 3 && m.bgr && m.inBlack == -1.0f && m.outWhite == 1.0f && m.warnings.empty(),
          "import_model.py sidecar parses");

    Check(!nire::ParseModelInfo(R"({"kind": "frame-generation"})", m).empty(), "a frame-generation sidecar is refused");
    Check(!nire::ParseModelInfo(R"({"color_order": "rgba"})", m).empty(), "bad colour order refused");
    Check(!nire::ParseModelInfo(R"({"input_range": [1, 1]})", m).empty(), "empty value range refused");
    Check(!nire::ParseModelInfo(R"({"input_multiple": 0})", m).empty(), "bad input multiple refused");
    Check(!nire::ParseModelInfo(R"({"scale": "2"})", m).empty(), "non-numeric scale refused");
    Check(!nire::ParseModelInfo("[1, 2]", m).empty(), "non-object sidecar refused");
    Check(!nire::ParseModelInfo("{oops", m).empty(), "broken JSON refused with a reason");
    Check(nire::ParseModelInfo(R"({"trained": false})", m).empty() && !m.warnings.empty(), "untrained model warns, not fails");
    Check(nire::ParseModelInfo(R"({"schema": 3, "future": {"x": 1}})", m).empty() && !m.warnings.empty(),
          "newer schema warns, not fails");
    Check(nire::ParseModelInfo(R"({"model_config": {"unshuffle": 4}})", m).empty() && m.inputMultiple == 4,
          "input multiple falls back to the model's unshuffle");
}

static void CacheNameTests() {
    nire::EngineCacheKey k;
    k.modelStem = "gta6 best";
    k.modelPath = "C:/models/gta6 best.onnx";
    k.modelBytes = 123456;
    k.modelWriteTime = 1000;
    k.gpuName = "NVIDIA GeForce RTX 2070 SUPER";
    k.computeMajor = 7; k.computeMinor = 5; k.trtMajor = 11; k.trtMinor = 5;
    k.minW = k.optW = k.maxW = 2560; k.minH = k.optH = k.maxH = 1440;
    const std::string a = nire::EngineCacheName(k);
    Check(a == nire::EngineCacheName(k), "cache name is deterministic");
    Check(a.find(' ') == std::string::npos && a.find(':') == std::string::npos && a.find('/') == std::string::npos,
          "cache name is file-name safe");
    Check(a.rfind("gta6_best.NVIDIA_GeForce_RTX_2070_SUPER.sm75.trt11.5.2560x1440.", 0) == 0 &&
          a.size() > 7 && a.substr(a.size() - 7) == ".engine", "cache name layout");
    auto changed = [&](auto edit) { nire::EngineCacheKey c = k; edit(c); return nire::EngineCacheName(c) != a; };
    Check(changed([](auto& c) { c.modelWriteTime = 1001; }), "re-exported model (new time) gets a new engine");
    Check(changed([](auto& c) { c.modelBytes = 123457; }), "re-exported model (new size) gets a new engine");
    Check(changed([](auto& c) { c.modelPath = "D:/other/gta6 best.onnx"; }), "same name, other folder: other engine");
    Check(changed([](auto& c) { c.optW = c.minW = c.maxW = 1920; }), "other input size: other engine");
    Check(changed([](auto& c) { c.trtMinor = 6; }), "other TensorRT: other engine");
}

// ------------------------------------------------------------ output size + resampling

static void TileShapeTests() {
    using nire::TileSideForShape;
    Check(TileSideForShape({512, 512}, {1920, 1080}, 2) == 512, "square tile inside the frame");
    Check(TileSideForShape({1536, 1080}, {1920, 1080}, 2) == 1536, "tile taller than the frame is cut to it");
    Check(TileSideForShape({1920, 512}, {1920, 1080}, 2) == 0, "a strip as wide as the frame isn't a PlanTiles tile");
    Check(TileSideForShape({64, 48}, {1920, 1080}, 1) == 0, "fixed non-square model input can't be tiled");
    Check(TileSideForShape({1536, 1536}, {1920, 1080}, 2) == 0, "tile bigger than the frame can't run");
    Check(TileSideForShape({510, 510}, {1920, 1080}, 4) == 0, "tile not a multiple of the model's input multiple");
    // Whatever side it returns, PlanTiles really makes tiles of that shape.
    for (const auto& t : nire::PlanTiles(1920, 1080, TileSideForShape({1536, 1080}, {1920, 1080}, 2), 16, 2))
        Check(t.srcW == 1536 && t.srcH == 1080, "PlanTiles agrees with TileSideForShape");
}

static void FitTests() {
    auto fit = [](int w, int h, int ew, int eh) { const auto s = nire::FitWithin(w, h, 3840, 2160); return s.w == ew && s.h == eh; };
    Check(fit(5120, 2880, 3840, 2160), "x2 on 1440p fits 4K exactly");
    Check(fit(7680, 4320, 3840, 2160), "x4 on 1080p fits 4K exactly");
    Check(fit(3840, 2160, 3840, 2160), "x2 on 1080p stays native");
    Check(fit(2560, 1440, 2560, 1440), "smaller than 4K is never upscaled");
    Check(fit(6880, 2880, 3840, 1607), "ultrawide keeps its aspect");
    Check(nire::RoundUp(1366, 4) == 1368 && nire::RoundUp(1080, 8) == 1080 && nire::RoundUp(7, 1) == 7, "RoundUp");
    Check(nire::Lcm(2, 3) == 6 && nire::Lcm(4, 2) == 4 && nire::Gcd(3840, 2560) == 1280, "Gcd/Lcm");
}

// A stand-in for the model: native output pixel (x, y) of the whole image.
// Pixels past the valid image (the model's output for padding) are poison, so
// any tap that reads them shows up as a wrong value.
static float NativePixel(int x, int y, int c, int nativeW, int nativeH) {
    if (x >= nativeW || y >= nativeH) return 1000.0f;
    return static_cast<float>(std::sin(x * 0.37 + c) * 0.4 + std::cos(y * 0.23 - c) * 0.3 + ((x * 7 + y * 13) % 5) * 0.05);
}

struct Rendered { std::vector<float> rgb; std::vector<int> writes; };

// Runs PlanTiles + PlanUnpack + ResamplePixel exactly as NireStage and the kernel do.
static Rendered Render(int W, int H, nire::Scale s, int align, int tile, int overlap, int destW, int destH) {
    const int pw = nire::RoundUp(W, align), ph = nire::RoundUp(H, align);
    const nire::Size native{static_cast<int>(static_cast<long long>(W) * s.num / s.den),
                            static_cast<int>(static_cast<long long>(H) * s.num / s.den)};
    const auto tiles = tile ? nire::PlanTiles(pw, ph, tile, overlap, align)
                            : std::vector<nire::Tile>{{0, 0, pw, ph, 0, 0, pw, ph}};
    const auto maps = nire::PlanUnpack(tiles, s, native, {destW, destH});
    Rendered r{std::vector<float>(static_cast<size_t>(destW) * destH * 3, 0.0f),
               std::vector<int>(static_cast<size_t>(destW) * destH, 0)};
    const float rx = nire::Ratio(native.w, destW), ry = nire::Ratio(native.h, destH);
    for (const auto& m : maps) {
        auto fetch = [&](int tx, int ty, int c) {
            if (tx < 0 || ty < 0 || tx >= m.tensorW || ty >= m.tensorH) return -1000.0f; // outside the tensor
            return NativePixel(m.originX + tx, m.originY + ty, c, native.w, native.h);
        };
        for (int y = m.dstY0; y < m.dstY1; ++y)
            for (int x = m.dstX0; x < m.dstX1; ++x) {
                float out[3];
                if (native.w == destW && native.h == destH) {
                    for (int c = 0; c < 3; ++c) out[c] = fetch(x - m.originX, y - m.originY, c);
                } else {
                    nire::ResamplePixel(m, rx, ry, x, y, fetch, out);
                }
                const size_t i = static_cast<size_t>(y) * destW + x;
                for (int c = 0; c < 3; ++c) r.rgb[i * 3 + c] = out[c];
                ++r.writes[i];
            }
    }
    return r;
}

static bool OnceEach(const Rendered& r) { for (int n : r.writes) if (n != 1) return false; return true; }
static bool InRange(const Rendered& r) { for (float v : r.rgb) if (!(v > -1.0f && v < 1.5f)) return false; return true; }

static void ResampleTests() {
    const nire::Scale x2{2, 1}, x15{3, 2}, x4{4, 1};
    // x2 on 1440p into 4K (ratio 4/3), full frame and tiled: same image, every pixel once.
    {
        const auto full = Render(640, 360, x2, 1, 0, 0, 960, 540); // a 1/4-size 1440p -> 4K, same ratios
        const auto tiled = Render(640, 360, x2, 1, 128, 16, 960, 540);
        Check(OnceEach(full) && OnceEach(tiled), "x2 resample: every output pixel written exactly once");
        Check(InRange(full) && InRange(tiled), "x2 resample: no padding or out-of-tensor taps");
        Check(full.rgb == tiled.rgb, "x2 resample: tiles give exactly the full-frame image");
    }
    // x1.5, odd capture size (padding to the input multiple), native == dest (1:1 path).
    {
        const auto full = Render(250, 142, x15, 2, 0, 0, 375, 213);
        const auto tiled = Render(250, 142, x15, 2, 64, 8, 375, 213);
        Check(OnceEach(full) && OnceEach(tiled), "x1.5 padded 1:1: every output pixel written exactly once");
        Check(InRange(full) && InRange(tiled), "x1.5 padded 1:1: padding never reaches the output");
        Check(full.rgb == tiled.rgb, "x1.5 padded 1:1: tiles give exactly the full-frame image");
    }
    // x4 into a box half the native size, with a capture size not a multiple of 4.
    {
        const auto full = Render(201, 113, x4, 4, 0, 0, 402, 226);
        const auto tiled = Render(201, 113, x4, 4, 64, 12, 402, 226);
        Check(OnceEach(full) && OnceEach(tiled) && InRange(full) && InRange(tiled), "x4 padded resample: coverage");
        Check(full.rgb == tiled.rgb, "x4 padded resample: tiles give exactly the full-frame image");
    }
    // A flat image stays flat (weights are normalised), including at the edges.
    {
        nire::UnpackMap m;
        m.tensorW = m.nativeW = 40; m.tensorH = m.nativeH = 30;
        m.destW = 30; m.destH = 20;
        bool flat = true;
        auto fetch = [](int, int, int c) { return 0.25f + 0.25f * c; };
        for (int y = 0; y < m.destH; ++y)
            for (int x = 0; x < m.destW; ++x) {
                float o[3];
                nire::ResamplePixel(m, nire::Ratio(40, 30), nire::Ratio(30, 20), x, y, fetch, o);
                flat = flat && std::fabs(o[0] - 0.25f) < 1e-6f && std::fabs(o[1] - 0.5f) < 1e-6f && std::fabs(o[2] - 0.75f) < 1e-6f;
            }
        Check(flat, "resampling a flat image stays flat");
    }
    // Downscaling by exactly 2 averages each 2x2 block's neighbourhood symmetrically: a
    // horizontal ramp maps to the ramp value at the destination pixel centre.
    {
        nire::UnpackMap m;
        m.tensorW = m.nativeW = 64; m.tensorH = m.nativeH = 8;
        m.destW = 32; m.destH = 4;
        auto fetch = [](int x, int, int) { return static_cast<float>(x); };
        bool ramp = true;
        for (int x = 2; x < 30; ++x) { // away from the clamped edges
            float o[3];
            nire::ResamplePixel(m, 2.0f, 2.0f, x, 1, fetch, o);
            ramp = ramp && std::fabs(o[0] - (x * 2.0f + 0.5f)) < 1e-4f;
        }
        Check(ramp, "downscale by 2 keeps a linear ramp centred");
    }
    // DestSpan: adjacent native ranges give adjacent destination ranges.
    {
        bool ok = true;
        for (int n : {5120, 2049, 7680}) for (int d : {3840, 2160, 1607}) {
            int prev = 0;
            for (int a = 0; a < n; a += 97) {
                const int b = std::min(n, a + 97);
                const auto sp = nire::DestSpan(a, b, n, d);
                ok = ok && sp.first == prev && sp.second >= sp.first;
                prev = sp.second;
            }
            ok = ok && prev == d;
        }
        Check(ok, "DestSpan partitions the destination exactly");
    }
}

int main() {
    JsonTests();
    EngineMetaTests();
    SidecarTests();
    TileShapeTests();
    CacheNameTests();
    FitTests();
    ResampleTests();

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
