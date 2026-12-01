#pragma once
// What DirectView knows about an upscaler model, read from the "<model>.nire.json"
// sidecar next to the .onnx (written by tools/nire/export_onnx.py for NIRE's own
// models and by tools/nire/import_model.py for any other ONNX upscaler). The
// sidecar is optional: without one, DirectView assumes NIRE's own conventions
// (RGB, values 0..1, any input size) and measures the scale from the engine.
//
// Also the engine-cache naming rules. Header-only and platform-neutral so it
// is unit-tested everywhere (tests/NireTests.cpp). Schema: docs/NIRE.md.

#include "../MiniJson.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace nire {

struct ModelInfo {
    bool fromSidecar = false;
    int schema = 1;
    std::string name;          // shown in the Experimental tab; empty = use the file name
    std::string arch;          // informational, e.g. "nire-sr1"
    double scale = 0.0;        // what the sidecar claims; 0 = unknown. The engine's shapes decide.
    int inputMultiple = 1;     // input width/height must be a multiple; DirectView pads to it
    int receptiveRadius = -1;  // input pixels; -1 = unknown (a safe default is used for tiling)
    bool bgr = false;          // channel order of the tensors
    double inBlack = 0.0, inWhite = 1.0;   // tensor value that means black / white at the input
    double outBlack = 0.0, outWhite = 1.0; // same for the output
    std::string precision;     // "fp16" / "fp32" as exported; informational (the engine is authoritative)
    bool trainedKnown = false, trained = true;
    std::string license, sourceUrl;
    std::vector<std::string> warnings; // shown in the status line, never fatal

    // Pack: tensor = pixel01 * InScale() + InBias(). Unpack: pixel01 = tensor * OutScale() + OutBias().
    float InScale() const { return static_cast<float>(inWhite - inBlack); }
    float InBias() const { return static_cast<float>(inBlack); }
    float OutScale() const { return static_cast<float>(1.0 / (outWhite - outBlack)); }
    float OutBias() const { return static_cast<float>(-outBlack / (outWhite - outBlack)); }
};

namespace detail {

inline std::string Lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline bool Integer(const minijson::Value* v, int& out) {
    if (!v || !v->IsNumber() || !std::isfinite(v->number) || v->number != std::floor(v->number)) return false;
    if (v->number < -1e9 || v->number > 1e9) return false;
    out = static_cast<int>(v->number);
    return true;
}

// [black, white] pair; returns an error message or empty.
inline std::string Range(const minijson::Value* v, const char* key, double& black, double& white) {
    if (!v) return {};
    if (!v->IsArray() || v->array.size() != 2 || !v->array[0].IsNumber() || !v->array[1].IsNumber())
        return std::string("\"") + key + "\" must be two numbers, e.g. [0, 1] or [0, 255]";
    const double a = v->array[0].number, b = v->array[1].number;
    if (!std::isfinite(a) || !std::isfinite(b) || a == b)
        return std::string("\"") + key + "\" must be two different finite numbers";
    black = a;
    white = b;
    return {};
}

} // namespace detail

// Parses a sidecar. Returns an empty string on success, otherwise a one-line
// reason the file can't be used (shown to the user).
inline std::string ParseModelInfo(const std::string& text, ModelInfo& m) {
    using detail::Integer;
    minijson::Value root;
    std::string error;
    if (!minijson::Parse(text, root, error)) return "the model's .nire.json is not valid JSON: " + error;
    if (!root.IsObject()) return "the model's .nire.json must contain a JSON object";
    m = ModelInfo{};
    m.fromSidecar = true;

    if (const auto* v = root.Get("schema")) {
        if (!Integer(v, m.schema) || m.schema < 1) return "\"schema\" must be a positive whole number";
        if (m.schema > 2) m.warnings.push_back("sidecar schema " + std::to_string(m.schema) +
                                               " is newer than this DirectView; unknown fields are ignored");
    }
    if (const auto* v = root.Get("kind"); v && v->IsString()) {
        const std::string kind = detail::Lower(v->string);
        if (kind != "upscaler")
            return "this file describes a \"" + v->string + "\" model, not an upscaler";
    }
    if (const auto* v = root.Get("name"); v && v->IsString()) m.name = v->string;

    const minijson::Value* config = root.Get("model_config"); // schema 1 (NIRE's own exports)
    if (const auto* v = root.Get("arch"); v && v->IsString()) m.arch = v->string;
    else if (config) if (const auto* a = config->Get("arch"); a && a->IsString()) m.arch = a->string;

    if (const auto* v = root.Get("scale"); v && !v->IsNull()) {
        if (!v->IsNumber() || !(v->number > 0.0) || v->number > 16.0)
            return "\"scale\" must be a number between 0 and 16";
        m.scale = v->number;
    }

    if (const auto* v = root.Get("input_multiple"); v && !v->IsNull()) {
        if (!Integer(v, m.inputMultiple) || m.inputMultiple < 1 || m.inputMultiple > 64)
            return "\"input_multiple\" must be a whole number from 1 to 64";
    } else if (config) {
        int u = 0;
        if (Integer(config->Get("unshuffle"), u) && u >= 1 && u <= 64) m.inputMultiple = u;
    }

    if (const auto* v = root.Get("receptive_radius"); v && !v->IsNull()) {
        if (!Integer(v, m.receptiveRadius) || m.receptiveRadius < 0 || m.receptiveRadius > 1024)
            return "\"receptive_radius\" must be a whole number from 0 to 1024";
    }

    if (const auto* v = root.Get("color_order"); v && !v->IsNull()) {
        const std::string order = v->IsString() ? detail::Lower(v->string) : std::string();
        if (order == "bgr") m.bgr = true;
        else if (order != "rgb") return "\"color_order\" must be \"rgb\" or \"bgr\"";
    }
    if (auto why = detail::Range(root.Get("input_range"), "input_range", m.inBlack, m.inWhite); !why.empty())
        return why;
    if (auto why = detail::Range(root.Get("output_range"), "output_range", m.outBlack, m.outWhite); !why.empty())
        return why;

    if (const auto* v = root.Get("precision"); v && v->IsString()) m.precision = detail::Lower(v->string);
    if (const auto* v = root.Get("trained"); v && v->IsBool()) { m.trainedKnown = true; m.trained = v->boolean; }
    if (!m.trained) m.warnings.push_back("this model is untrained (plain bilinear); use it only to test speed");
    if (const auto* v = root.Get("license"); v && v->IsString()) m.license = v->string;
    if (const auto* v = root.Get("source_url"); v && v->IsString()) m.sourceUrl = v->string;
    return {};
}

// ------------------------------------------------------------ engine cache

// File-name-safe, short. Keeps letters, digits, '-', '_' and '.'.
inline std::string SafeFilePart(const std::string& s, std::size_t maxLen) {
    std::string out;
    for (char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        out += (std::isalnum(u) || c == '-' || c == '_' || c == '.') && u < 0x80 ? c : '_';
        if (out.size() >= maxLen) break;
    }
    while (!out.empty() && out.back() == '.') out.pop_back(); // Windows drops trailing dots
    return out.empty() ? std::string("model") : out;
}

inline std::uint64_t Fnv1a(const std::string& s, std::uint64_t h = 1469598103934665603ull) {
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}

struct EngineCacheKey {
    std::string modelStem;            // ONNX file name without extension
    std::string modelPath;            // full path (UTF-8): two files with the same name don't collide
    std::uint64_t modelBytes = 0;     // ONNX size and last-write time: a re-export never reuses a stale engine
    std::int64_t modelWriteTime = 0;
    std::string gpuName;
    int computeMajor = 0, computeMinor = 0;
    int trtMajor = 0, trtMinor = 0;
    int minW = 0, minH = 0, optW = 0, optH = 0, maxW = 0, maxH = 0; // input shape profile
};

// "<model>.<gpu>.sm75.trt11.5.2560x1440.<hash>.engine"
inline std::string EngineCacheName(const EngineCacheKey& k) {
    const std::string identity = k.modelPath + "|" + std::to_string(k.modelBytes) + "|" + std::to_string(k.modelWriteTime) +
                                 "|" + std::to_string(k.minW) + "x" + std::to_string(k.minH) + "|" +
                                 std::to_string(k.maxW) + "x" + std::to_string(k.maxH);
    char hash[17];
    static const char* hex = "0123456789abcdef";
    std::uint64_t h = Fnv1a(identity);
    for (int i = 15; i >= 0; --i) { hash[i] = hex[h & 15]; h >>= 4; }
    hash[16] = '\0';
    return SafeFilePart(k.modelStem, 48) + "." + SafeFilePart(k.gpuName, 32) + ".sm" + std::to_string(k.computeMajor) +
           std::to_string(k.computeMinor) + ".trt" + std::to_string(k.trtMajor) + "." + std::to_string(k.trtMinor) +
           "." + std::to_string(k.optW) + "x" + std::to_string(k.optH) + "." + std::string(hash, 8) + ".engine";
}

} // namespace nire
