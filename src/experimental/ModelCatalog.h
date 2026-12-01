#pragma once
// Default models per GPU: which shipped upscaler (NIRE) or frame-generation
// (RIFE) file DirectView uses when the user has not picked one.
//
// Portable and dependency-free (no CUDA or TensorRT; Windows only for
// DefaultManifestDirs), so it is unit-tested on every platform
// (tests/ModelCatalogTests.cpp).
//
// The rules live in data, not code: models/manifest.json (written by
// tools/models/build_pack.py) has an ordered rule list per kind. The first
// rule whose GPU class/family and capture size match, and whose file exists,
// wins. A manifest in %LOCALAPPDATA%\PS5DirectView\models\ is read before the
// one next to the exe, so your own models can become the default without
// touching the shipped folder. A file picked in the Experimental tab always
// wins over any default.
//
//   {
//     "schema": 1,
//     "rules": {
//       "framegen": [
//         {"match": ["heavy"], "max_long_side": 2560, "file": "rife/rife-v4.26-heavy_s1.0_fp16.onnx"},
//         {"match": ["light", "medium", "heavy"], "file": "rife/rife-v4.25-lite_s0.5_fp16.onnx"}
//       ],
//       "upscaler": [ ... ]
//     },
//     "models": [ {"file": "...", "kind": "framegen", "name": "RIFE 4.26 heavy", "license": "MIT", ...} ]
//   }
//
// "match" takes GPU classes (light / medium / heavy) and/or families
// (gtx16, rtx20, rtx30, rtx40, rtx50, newer). "max_long_side" limits a rule to
// frames whose longer side is at most that many pixels (for example: full
// flow resolution up to 1440p, half above).

#include "MiniJson.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h> // GetModuleFileNameW for DefaultManifestDirs()
#endif

namespace modelcat {

// UTF-8 text of a path for messages (path::string() can throw on Windows for
// names outside the ANSI code page, e.g. a non-Latin user name in LOCALAPPDATA).
inline std::string PathText(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

// ------------------------------------------------------------------ GPU tiers

enum class GpuClass { Unsupported, Light, Medium, Heavy };

inline const char* ClassName(GpuClass c) {
    switch (c) {
    case GpuClass::Light: return "light";
    case GpuClass::Medium: return "medium";
    case GpuClass::Heavy: return "heavy";
    default: return "unsupported";
    }
}

struct GpuDesc {
    std::string name;            // e.g. "NVIDIA GeForce RTX 2070 SUPER"
    int computeMajor = 0;        // 0 = unknown (then the name decides)
    int computeMinor = 0;
    int smCount = 0;             // cudaDeviceProp::multiProcessorCount, 0 = unknown
    std::uint64_t vramBytes = 0; // 0 = unknown
};

struct GpuTier {
    std::string family;          // gtx16, rtx20, rtx30, rtx40, rtx50, newer, unsupported
    GpuClass cls = GpuClass::Unsupported;
    std::string reason;          // one line for the log and the Experimental tab
};

namespace detail {
inline std::string Upper(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}
inline bool Has(const std::string& upperName, const char* what) { return upperName.find(what) != std::string::npos; }

// RTX/GTX model number from a marketing name ("RTX 4060 Ti" -> 4060), 0 if none.
inline int ModelNumber(const std::string& upperName) {
    for (const char* key : {"RTX ", "GTX "}) {
        const size_t p = upperName.find(key);
        if (p == std::string::npos) continue;
        const int n = std::atoi(upperName.c_str() + p + 4);
        if (n >= 1000 && n <= 9999) return n;
    }
    return 0;
}

inline GpuClass Lower(GpuClass c) {
    return c == GpuClass::Heavy ? GpuClass::Medium : c == GpuClass::Medium ? GpuClass::Light : c;
}
} // namespace detail

// Sorts an NVIDIA GPU into a family (its generation) and a class (how heavy a
// model it can run in real time). The class follows the generation, then
// moves down for small chips: compute capability alone cannot tell an
// RTX 4060 (24 SMs) from an RTX 4090 (128 SMs), or a GTX 1660 from an
// RTX 2080 Ti. RTX 20 = light, RTX 30 = medium, RTX 40/50 = heavy.
inline GpuTier ClassifyGpu(const GpuDesc& g) {
    using detail::Has;
    const std::string up = detail::Upper(g.name);
    const int number = detail::ModelNumber(up);
    int cc = g.computeMajor * 10 + g.computeMinor;
    if (cc == 0) { // no CUDA info: infer the generation from the name
        if (Has(up, "RTX") && number >= 5000 && number < 6000) cc = 120;
        else if (Has(up, "RTX") && number >= 4000 && number < 5000) cc = 89;
        else if (Has(up, "RTX") && number >= 3000 && number < 4000) cc = 86;
        else if ((Has(up, "RTX") && number >= 2000 && number < 3000) || (Has(up, "GTX") && number >= 1600 && number < 1700) ||
                 Has(up, "TITAN RTX") || Has(up, "QUADRO RTX"))
            cc = 75;
    }

    GpuTier t;
    if (cc < 75) {
        t.family = "unsupported";
        t.cls = GpuClass::Unsupported;
        t.reason = (g.name.empty() ? std::string("This GPU") : g.name) +
                   " is older than Turing; TensorRT 11 needs an RTX 20 / GTX 16 or newer.";
        return t;
    }
    if (cc == 75) {
        const bool gtx = Has(up, "GTX") || Has(up, "MX");
        t.family = gtx ? "gtx16" : "rtx20";
        t.cls = GpuClass::Light;
        if (!gtx && g.smCount >= 64) t.cls = GpuClass::Medium; // RTX 2080 Ti / TITAN RTX
    } else if (cc >= 80 && cc < 89) {
        t.family = "rtx30";
        t.cls = GpuClass::Medium;
        if (g.smCount > 0 && g.smCount < 30) t.cls = GpuClass::Light; // RTX 3050 / 3060
        else if (g.smCount == 0 && (number == 3050 || number == 3060)) t.cls = GpuClass::Light;
    } else if (cc == 89 || (cc >= 100 && cc < 130)) {
        t.family = cc == 89 ? "rtx40" : "rtx50";
        t.cls = GpuClass::Heavy;
        // RTX 4060 / 4060 Ti / 5060 / 5060 Ti class: fast for their size, not 4090 fast.
        if (g.smCount > 0 && g.smCount < 40) t.cls = GpuClass::Medium;
        else if (g.smCount == 0 && number % 100 <= 60) t.cls = GpuClass::Medium;
    } else {
        t.family = "newer";
        t.cls = GpuClass::Heavy;
    }
    // A full 3840x2160 pipeline needs a few hundred MB on top of the models;
    // under 6 GB stay on the light models whatever the chip.
    if (g.vramBytes > 0 && g.vramBytes < (std::uint64_t(6) << 30) && t.cls != GpuClass::Light) t.cls = GpuClass::Light;

    std::ostringstream r;
    r << (g.name.empty() ? std::string("GPU") : g.name) << ": " << t.family << ", " << ClassName(t.cls)
      << " models";
    if (g.computeMajor) r << " (compute " << g.computeMajor << "." << g.computeMinor;
    if (g.computeMajor && g.smCount) r << ", " << g.smCount << " SMs";
    if (g.computeMajor) r << ")";
    t.reason = r.str();
    return t;
}

// ------------------------------------------------------------------ manifest

struct Rule {
    std::vector<std::string> match; // classes and/or families
    int maxLongSide = 0;            // 0 = any frame size
    std::string file;               // relative to the manifest's folder
};

struct ModelInfo {
    std::string file, kind, name, license, source;
};

struct Manifest {
    int schema = 0;
    std::map<std::string, std::vector<Rule>> rules; // kind -> ordered rules
    std::vector<ModelInfo> models;

    const ModelInfo* Find(const std::string& file) const {
        for (const auto& m : models)
            if (m.file == file) return &m;
        return nullptr;
    }
};

namespace detail {
inline std::string Str(const minijson::Value& o, const char* key) {
    const minijson::Value* v = o.Get(key);
    return v && v->IsString() ? v->string : std::string();
}
inline double Num(const minijson::Value& o, const char* key, double fallback) {
    const minijson::Value* v = o.Get(key);
    return v && v->IsNumber() ? v->number : fallback;
}
} // namespace detail

inline bool ParseManifest(const std::string& text, Manifest& m, std::string& err) {
    using detail::Num;
    using detail::Str;
    m = Manifest{};
    minijson::Value j;
    if (!minijson::Parse(text, j, err)) return false;
    if (!j.IsObject()) { err = "the manifest is not a JSON object"; return false; }
    m.schema = static_cast<int>(Num(j, "schema", 0));
    if (m.schema != 1) { err = "unsupported manifest schema " + std::to_string(m.schema) + " (expected 1)"; return false; }
    if (const minijson::Value* rules = j.Get("rules"); rules && rules->IsObject()) {
        for (const auto& [kind, list] : rules->object) {
            if (!list.IsArray()) { err = "rules." + kind + " is not a list"; return false; }
            auto& out = m.rules[kind];
            out.clear(); // the last duplicate key wins, as in minijson::Value::Get
            for (const minijson::Value& r : list.array) {
                Rule rule;
                rule.file = Str(r, "file");
                rule.maxLongSide = static_cast<int>(Num(r, "max_long_side", 0));
                if (const minijson::Value* match = r.Get("match"); match && match->IsArray())
                    for (const minijson::Value& s : match->array)
                        if (s.IsString()) rule.match.push_back(s.string);
                if (rule.file.empty() || rule.match.empty()) {
                    err = "a rule in rules." + kind + " has no \"file\" or no \"match\" list";
                    return false;
                }
                out.push_back(std::move(rule));
            }
        }
    }
    if (const minijson::Value* models = j.Get("models"); models && models->IsArray())
        for (const minijson::Value& e : models->array)
            m.models.push_back({Str(e, "file"), Str(e, "kind"), Str(e, "name"), Str(e, "license"), Str(e, "source_url")});
    return true;
}

struct Pick {
    std::string file;   // relative to the manifest folder
    std::string name;   // display name from "models", or the file name
    std::string reason; // why this one, for the log / tab
};

// First matching rule whose file exists. `exists` gets the rule's relative path.
inline std::optional<Pick> PickDefault(const Manifest& m, const std::string& kind, const GpuTier& tier,
                                       int frameWidth, int frameHeight,
                                       const std::function<bool(const std::string&)>& exists, std::string& why) {
    if (tier.cls == GpuClass::Unsupported) { why = tier.reason; return std::nullopt; }
    const auto it = m.rules.find(kind);
    if (it == m.rules.end() || it->second.empty()) { why = "the manifest has no default " + kind + " rules"; return std::nullopt; }
    const int longSide = std::max(frameWidth, frameHeight);
    std::string missing;
    int largestFit = 0; // biggest max_long_side among this class's rules that the frame was too big for
    for (const Rule& r : it->second) {
        const bool matches = std::any_of(r.match.begin(), r.match.end(), [&](const std::string& s) {
            return s == ClassName(tier.cls) || s == tier.family || s == "any";
        });
        if (!matches) continue;
        if (r.maxLongSide > 0 && longSide > r.maxLongSide) { largestFit = std::max(largestFit, r.maxLongSide); continue; }
        if (!exists(r.file)) { if (missing.empty()) missing = r.file; continue; }
        Pick p;
        p.file = r.file;
        const ModelInfo* info = m.Find(r.file);
        p.name = info && !info->name.empty() ? info->name : PathText(std::filesystem::path(r.file).filename());
        std::ostringstream o;
        o << p.name << " (default for " << ClassName(tier.cls) << " GPUs";
        if (longSide > 0) o << ", " << frameWidth << "x" << frameHeight;
        o << ")";
        p.reason = o.str();
        return p;
    }
    if (!missing.empty()) {
        why = "the default " + kind + " file " + missing + " is missing from the models folder";
    } else if (largestFit > 0) {
        why = "the default " + kind + " models are for frames up to " + std::to_string(largestFit) + " pixels wide; this one is " +
              std::to_string(frameWidth) + "x" + std::to_string(frameHeight);
    } else {
        why = "no default " + kind + " model is listed for " + std::string(ClassName(tier.cls)) + " GPUs";
    }
    return std::nullopt;
}

// Reads the manifests in `dirs` in order and returns the first default found,
// as an absolute path. Empty path + `why` when there is none.
inline std::filesystem::path FindDefaultModel(const std::vector<std::filesystem::path>& dirs, const std::string& kind,
                                              const GpuDesc& gpu, int frameWidth, int frameHeight, std::string& why,
                                              std::string* reason = nullptr) {
    const GpuTier tier = ClassifyGpu(gpu);
    std::string firstWhy;
    for (const auto& dir : dirs) {
        const auto path = dir / "manifest.json";
        std::error_code ec;
        if (!std::filesystem::exists(path, ec)) continue;
        std::ifstream in(path, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        Manifest m;
        std::string err;
        if (!ParseManifest(ss.str(), m, err)) {
            if (firstWhy.empty()) firstWhy = PathText(path) + ": " + err;
            continue;
        }
        auto pick = PickDefault(m, kind, tier, frameWidth, frameHeight,
                                [&](const std::string& rel) {
                                    std::error_code e;
                                    return std::filesystem::is_regular_file(dir / std::filesystem::path(rel), e);
                                },
                                err);
        if (pick) {
            if (reason) *reason = pick->reason + ". " + tier.reason;
            return (dir / std::filesystem::path(pick->file)).lexically_normal();
        }
        if (firstWhy.empty()) firstWhy = err;
    }
    why = firstWhy.empty() ? "no models folder with a manifest.json was found (expected models\\ next to "
                             "PS5DirectView.exe)"
                           : firstWhy;
    return {};
}

#ifdef _WIN32
// %LOCALAPPDATA%\PS5DirectView\models (your own defaults) then <exe dir>\models (shipped).
inline std::vector<std::filesystem::path> DefaultManifestDirs() {
    std::vector<std::filesystem::path> dirs;
    if (const wchar_t* local = _wgetenv(L"LOCALAPPDATA"); local && *local)
        dirs.push_back(std::filesystem::path(local) / L"PS5DirectView" / L"models");
    std::wstring exe(MAX_PATH, L'\0');
    for (;;) {
        const DWORD n = GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
        if (n == 0) break;
        if (n < exe.size()) {
            exe.resize(n);
            dirs.push_back(std::filesystem::path(exe).parent_path() / L"models");
            break;
        }
        exe.resize(exe.size() * 2);
    }
    return dirs;
}
#endif

} // namespace modelcat
