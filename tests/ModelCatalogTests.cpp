// Offline checks for the default-model catalog (src/experimental/ModelCatalog.h):
// GPU classes, the manifest format and the rule order. No GPU needed.
#include "experimental/ModelCatalog.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>

static int failures = 0;
static void Check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}

static modelcat::GpuTier Tier(const char* name, int major, int minor, int sms, double vramGB) {
    return modelcat::ClassifyGpu({name, major, minor, sms, static_cast<std::uint64_t>(vramGB * (1ull << 30))});
}

int main() {
    using modelcat::GpuClass;

    // --- GPU classes: RTX 20 light, RTX 30 medium, RTX 40/50 heavy, small chips one step down.
    auto t = Tier("NVIDIA GeForce RTX 2070 SUPER", 7, 5, 40, 8);
    Check(t.family == "rtx20" && t.cls == GpuClass::Light, "RTX 2070 Super is rtx20 / light");
    Check(t.reason.find("rtx20") != std::string::npos && t.reason.find("40 SMs") != std::string::npos, "reason names family and SMs");
    Check(Tier("NVIDIA GeForce RTX 2080 Ti", 7, 5, 68, 11).cls == GpuClass::Medium, "RTX 2080 Ti is medium");
    t = Tier("NVIDIA GeForce GTX 1660 SUPER", 7, 5, 22, 6);
    Check(t.family == "gtx16" && t.cls == GpuClass::Light, "GTX 1660 is gtx16 / light");
    Check(Tier("NVIDIA GeForce RTX 3080", 8, 6, 68, 10).cls == GpuClass::Medium, "RTX 3080 is medium");
    Check(Tier("NVIDIA GeForce RTX 3060", 8, 6, 28, 12).cls == GpuClass::Light, "RTX 3060 (28 SMs) is light");
    t = Tier("NVIDIA GeForce RTX 4090", 8, 9, 128, 24);
    Check(t.family == "rtx40" && t.cls == GpuClass::Heavy, "RTX 4090 is rtx40 / heavy");
    Check(Tier("NVIDIA GeForce RTX 4060", 8, 9, 24, 8).cls == GpuClass::Medium, "RTX 4060 is medium");
    Check(Tier("NVIDIA GeForce RTX 4070", 8, 9, 46, 12).cls == GpuClass::Heavy, "RTX 4070 is heavy");
    t = Tier("NVIDIA GeForce RTX 5080", 12, 0, 84, 16);
    Check(t.family == "rtx50" && t.cls == GpuClass::Heavy, "RTX 5080 is rtx50 / heavy");
    Check(Tier("NVIDIA GeForce RTX 5060", 12, 0, 30, 8).cls == GpuClass::Medium, "RTX 5060 is medium");
    Check(Tier("NVIDIA GeForce RTX 4050 Laptop GPU", 8, 9, 20, 6).cls == GpuClass::Medium, "RTX 4050 laptop is medium");
    Check(Tier("NVIDIA GeForce RTX 3050 Laptop GPU", 8, 6, 16, 4).cls == GpuClass::Light, "4 GB VRAM stays light");
    Check(Tier("NVIDIA GeForce RTX 4070 Laptop GPU", 8, 9, 36, 5.6).cls == GpuClass::Light, "under 6 GB VRAM stays light");
    t = Tier("NVIDIA GeForce GTX 1080", 6, 1, 20, 8);
    Check(t.cls == GpuClass::Unsupported && t.family == "unsupported", "Pascal is unsupported");
    Check(t.reason.find("Turing") != std::string::npos, "unsupported reason says why");
    Check(Tier("Future GPU", 13, 0, 200, 32).family == "newer", "unknown newer GPU counts as newer / heavy");

    // Name only (no CUDA info).
    Check(Tier("NVIDIA GeForce RTX 2070 SUPER", 0, 0, 0, 0).family == "rtx20", "name-only RTX 20");
    Check(Tier("NVIDIA GeForce RTX 4090", 0, 0, 0, 0).cls == GpuClass::Heavy, "name-only RTX 4090 heavy");
    Check(Tier("NVIDIA GeForce RTX 4060 Ti", 0, 0, 0, 0).cls == GpuClass::Medium, "name-only RTX 4060 Ti medium");
    Check(Tier("NVIDIA GeForce RTX 3060", 0, 0, 0, 0).cls == GpuClass::Light, "name-only RTX 3060 light");
    Check(Tier("NVIDIA GeForce RTX 5070", 0, 0, 0, 0).cls == GpuClass::Heavy, "name-only RTX 5070 heavy");
    Check(Tier("AMD Radeon RX 7900 XTX", 0, 0, 0, 0).cls == GpuClass::Unsupported, "non-NVIDIA is unsupported");

    // --- Manifest parsing.
    const std::string manifest = R"({
      "schema": 1,
      "rules": {
        "framegen": [
          {"match": ["heavy"], "max_long_side": 2560, "file": "rife/heavy_s1.onnx"},
          {"match": ["medium", "heavy"], "file": "rife/v426_s05.onnx"},
          {"match": ["light"], "max_long_side": 1920, "file": "rife/lite_s1.onnx"},
          {"match": ["any"], "file": "rife/lite_s05.onnx"}
        ],
        "upscaler": [
          {"match": ["rtx20", "gtx16"], "file": "nire/light.onnx"},
          {"match": ["medium", "heavy"], "file": "nire/missing.onnx"}
        ]
      },
      "models": [
        {"file": "rife/heavy_s1.onnx", "kind": "framegen", "name": "RIFE 4.26 heavy", "license": "MIT",
         "source_url": "https:\/\/github.com\/hzwer\/Practical-RIFE"}
      ]
    })";
    modelcat::Manifest m;
    std::string err;
    Check(modelcat::ParseManifest(manifest, m, err), "manifest parses");
    Check(m.rules["framegen"].size() == 4 && m.rules["upscaler"].size() == 2, "rule lists read in order");
    Check(m.rules["framegen"][0].maxLongSide == 2560, "max_long_side read");
    Check(m.models.size() == 1 && m.models[0].source == "https://github.com/hzwer/Practical-RIFE", "escaped URL read");

    modelcat::Manifest bad;
    Check(!modelcat::ParseManifest(R"({"schema": 2, "rules": {}})", bad, err) && err.find("schema") != std::string::npos,
          "wrong schema refused");
    Check(!modelcat::ParseManifest(R"({"schema": 1, "rules": {"framegen": [{"file": "x.onnx"}]}})", bad, err),
          "rule without match refused");
    Check(!modelcat::ParseManifest("{\"schema\": 1,", bad, err), "truncated JSON refused");

    // --- Picking.
    const std::set<std::string> present = {"rife/heavy_s1.onnx", "rife/v426_s05.onnx", "rife/lite_s1.onnx",
                                           "rife/lite_s05.onnx", "nire/light.onnx"};
    auto exists = [&](const std::string& f) { return present.count(f) > 0; };
    const auto heavy = Tier("NVIDIA GeForce RTX 4090", 8, 9, 128, 24);
    const auto light = Tier("NVIDIA GeForce RTX 2070 SUPER", 7, 5, 40, 8);
    const auto medium = Tier("NVIDIA GeForce RTX 3080", 8, 6, 68, 10);

    auto p = modelcat::PickDefault(m, "framegen", heavy, 2560, 1440, exists, err);
    Check(p && p->file == "rife/heavy_s1.onnx" && p->name == "RIFE 4.26 heavy", "heavy GPU at 1440p gets the heavy model");
    Check(p && p->reason.find("heavy GPUs") != std::string::npos, "pick reason names the class");
    p = modelcat::PickDefault(m, "framegen", heavy, 3840, 2160, exists, err);
    Check(p && p->file == "rife/v426_s05.onnx", "heavy GPU at 4K drops to the half-resolution flow model");
    p = modelcat::PickDefault(m, "framegen", light, 1920, 1080, exists, err);
    Check(p && p->file == "rife/lite_s1.onnx", "light GPU at 1080p gets lite s1.0");
    p = modelcat::PickDefault(m, "framegen", light, 2560, 1440, exists, err);
    Check(p && p->file == "rife/lite_s05.onnx", "light GPU at 1440p gets lite s0.5 via the catch-all");
    p = modelcat::PickDefault(m, "framegen", medium, 1920, 1080, exists, err);
    Check(p && p->file == "rife/v426_s05.onnx", "medium GPU skips heavy-only rules");

    p = modelcat::PickDefault(m, "upscaler", light, 1920, 1080, exists, err);
    Check(p && p->file == "nire/light.onnx", "family match (rtx20) works");
    p = modelcat::PickDefault(m, "upscaler", medium, 1920, 1080, exists, err);
    Check(!p && err.find("missing") != std::string::npos, "missing file is reported, not loaded");
    p = modelcat::PickDefault(m, "upscaler", Tier("NVIDIA GeForce GTX 1080", 6, 1, 20, 8), 1920, 1080, exists, err);
    Check(!p && err.find("Turing") != std::string::npos, "unsupported GPU gets no default");
    p = modelcat::PickDefault(m, "upscaler", light, 3840, 2160, exists, err);
    Check(p && p->file == "nire/light.onnx", "rule without max_long_side takes any size");
    modelcat::Manifest sized;
    Check(modelcat::ParseManifest(R"({"schema": 1, "rules": {"upscaler": [
            {"match": ["any"], "max_long_side": 2560, "file": "nire/light.onnx"}]}})", sized, err), "sized manifest parses");
    p = modelcat::PickDefault(sized, "upscaler", light, 3840, 2160, exists, err);
    Check(!p && err.find("up to 2560") != std::string::npos && err.find("3840x2160") != std::string::npos,
          "too-big frame says so");
    p = modelcat::PickDefault(m, "denoiser", heavy, 1920, 1080, exists, err);
    Check(!p && err.find("no default denoiser") != std::string::npos, "unknown kind reported");

    // --- Folder search: the first folder with a usable default wins.
    const auto root = std::filesystem::temp_directory_path() / "dv_modelcat_test";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "user");
    std::filesystem::create_directories(root / "shipped" / "rife");
    {
        std::ofstream(root / "shipped" / "manifest.json") << manifest;
        std::ofstream(root / "shipped" / "rife" / "lite_s1.onnx") << "x";
        std::ofstream(root / "user" / "manifest.json") << "{ not json";
    }
    std::string why, reason;
    auto path = modelcat::FindDefaultModel({root / "user", root / "shipped"}, "framegen",
                                           {"NVIDIA GeForce RTX 2070 SUPER", 7, 5, 40, 8ull << 30}, 1920, 1080, why, &reason);
    Check(path == (root / "shipped" / "rife" / "lite_s1.onnx").lexically_normal(), "broken user manifest falls through to shipped");
    Check(reason.find("rtx20") != std::string::npos, "reason includes the GPU tier");
    path = modelcat::FindDefaultModel({root / "nowhere"}, "framegen", {"NVIDIA GeForce RTX 2070 SUPER", 7, 5, 40, 0}, 1920,
                                      1080, why);
    Check(path.empty() && why.find("manifest.json") != std::string::npos, "no models folder is explained");
    std::filesystem::remove_all(root);

#ifdef DV_SOURCE_DIR
    // --- The shipped pack (models/manifest.json): what common GPUs really get.
    const auto shipped = std::filesystem::path(DV_SOURCE_DIR) / "models";
    if (std::filesystem::exists(shipped / "manifest.json")) {
        auto pick = [&](const char* gpu, int major, int minor, int sms, int vramGB, const char* kind, int w, int h) {
            std::string whyNot;
            const auto f = modelcat::FindDefaultModel({shipped}, kind, {gpu, major, minor, sms, std::uint64_t(vramGB) << 30},
                                                      w, h, whyNot);
            return f.empty() ? "none: " + whyNot : f.filename().string();
        };
        const char* r2070 = "NVIDIA GeForce RTX 2070 SUPER";
        const char* r3080 = "NVIDIA GeForce RTX 3080";
        const char* r4090 = "NVIDIA GeForce RTX 4090";
        Check(pick(r2070, 7, 5, 40, 8, "upscaler", 1920, 1080) == "nire_small_x2.onnx", "2070 Super 1080p: small upscaler");
        Check(pick(r2070, 7, 5, 40, 8, "upscaler", 2560, 1440) == "nire_small_x2.onnx", "2070 Super 1440p: small upscaler");
        Check(pick(r2070, 7, 5, 40, 8, "upscaler", 3840, 2160).find("up to 2560") != std::string::npos,
              "4K capture: no upscaler, and says why");
        Check(pick(r2070, 7, 5, 40, 8, "framegen", 0, 0) == "rife_v4.25-lite_s1.0_fp16.onnx", "2070 Super, size unknown: 4.25 lite");
        Check(pick(r2070, 7, 5, 40, 8, "framegen", 2560, 1440) == "rife_v4.25-lite_s1.0_fp16.onnx", "2070 Super 1440p: 4.25 lite");
        Check(pick(r2070, 7, 5, 40, 8, "framegen", 3840, 2160) == "rife_v4.25-lite_s1.0_fp16.onnx", "2070 Super 4K: 4.25 lite");
        Check(pick(r3080, 8, 6, 68, 10, "upscaler", 1920, 1080) == "nire_base_x2.onnx", "3080 1080p: base upscaler");
        Check(pick(r3080, 8, 6, 68, 10, "upscaler", 2560, 1440) == "nire_small_x2.onnx", "3080 1440p: small upscaler");
        Check(pick("NVIDIA GeForce RTX 3060", 8, 6, 28, 12, "upscaler", 1920, 1080) == "nire_small_x2.onnx",
              "3060 (light) 1080p: small upscaler");
        Check(pick("NVIDIA GeForce RTX 4060", 8, 9, 24, 8, "upscaler", 1920, 1080) == "nire_base_x2.onnx",
              "4060 (medium) 1080p: base upscaler");
        Check(pick(r3080, 8, 6, 68, 10, "framegen", 1920, 1080) == "rife_v4.25_s1.0_fp16.onnx", "3080 1080p: 4.25");
        Check(pick(r3080, 8, 6, 68, 10, "framegen", 3840, 2160) == "rife_v4.25-lite_s1.0_fp16.onnx", "3080 4K: 4.25 lite");
        Check(pick(r4090, 8, 9, 128, 24, "upscaler", 1920, 1080) == "nire_base_x2.onnx", "4090 1080p: base upscaler");
        Check(pick(r4090, 8, 9, 128, 24, "upscaler", 2560, 1440) == "nire_base_x2.onnx", "4090 1440p: base upscaler");
        Check(pick(r4090, 8, 9, 128, 24, "upscaler", 3840, 2160).find("up to 2560") != std::string::npos,
              "4090 4K capture: no upscaler, and says why");
        Check(pick(r4090, 8, 9, 128, 24, "framegen", 1920, 1080) == "rife_v4.25-heavy_s1.0_fp16.onnx", "4090 1080p: 4.25 heavy");
        Check(pick(r4090, 8, 9, 128, 24, "framegen", 2560, 1440) == "rife_v4.25_s1.0_fp16.onnx", "4090 1440p: 4.25");
        Check(pick(r4090, 8, 9, 128, 24, "framegen", 3840, 2160) == "rife_v4.25_s1.0_fp16.onnx", "4090 4K: 4.25");
        Check(pick("NVIDIA GeForce GTX 1080", 6, 1, 20, 8, "framegen", 1920, 1080).find("Turing") != std::string::npos,
              "Pascal gets no default, with the reason");
    } else {
        std::printf("note: %s has no manifest.json; shipped-pack checks skipped\n", shipped.string().c_str());
    }
#endif

    if (failures == 0) std::printf("ModelCatalogTests: all passed\n");
    return failures == 0 ? 0 : 1;
}
