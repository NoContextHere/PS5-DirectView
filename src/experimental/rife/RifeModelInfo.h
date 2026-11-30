#pragma once
// Reads the "<model>.onnx.json" sidecar written by tools/rife/export_onnx.py
// and checks it against what DirectView needs. Portable and dependency-free
// so it is unit-tested on every platform (tests/RifePacingTests.cpp).
//
// The sidecar is what lets DirectView refuse, with a clear reason, a file
// that is not a RIFE 4.x interpolator, was exported with untrained test
// weights, or (old fixed-size exports) was made for another capture size,
// instead of failing inside TensorRT or silently running something else.
//
// Format 2 (current exporter): any RIFE 4.x version ("rife-v4.25-lite",
// "rife-v4.26-heavy", ...), dynamic height/width padded to "pad_multiple",
// and an optional "timestep" input. Format 1 (first exporter): RIFE 4.26
// only, one fixed capture size, t = 0.5 baked in. Both load. Unknown keys
// are ignored, so tools may add their own (the models pack adds "kind",
// "name", "default_for", "license", ...).

#include <cstdlib>
#include <map>
#include <string>

namespace rife {

struct ModelInfo {
    int format = 1;
    std::string model;        // "rife-v4.26", "rife-v4.25-lite", ...
    std::string displayName;  // "RIFE 4.25 Lite"; derived from `model` when absent
    std::string precision;    // "fp16" or "fp32"
    double scale = 0.0;       // RIFE flow scale baked into the graph
    bool dynamic = false;     // height/width chosen at engine build time
    int padMultiple = 0;      // padded height/width must be a multiple of this
    std::string timestepInput; // name of the timestep input; empty = t baked in
    double timestep = 0.5;    // baked timestep (format 1 / no timestep input)
    // Fixed-size (format 1) exports only.
    int captureW = 0, captureH = 0, paddedW = 0, paddedH = 0;

    bool Half() const { return precision == "fp16"; }
};

namespace detail {

// Top-level keys of a flat JSON object -> raw value text (strings without
// their quotes, unescaped; arrays/objects/numbers/literals as written).
// Not a general JSON parser: enough for the sidecars our tools write, and
// strict enough that a key inside a nested object or a string can't be
// mistaken for a top-level one.
inline bool TopLevel(const std::string& j, std::map<std::string, std::string>& out) {
    size_t i = 0;
    auto ws = [&] { while (i < j.size() && (j[i] == ' ' || j[i] == '\t' || j[i] == '\r' || j[i] == '\n')) ++i; };
    auto str = [&](std::string& s) {
        if (i >= j.size() || j[i] != '"') return false;
        for (++i; i < j.size(); ++i) {
            const char c = j[i];
            if (c == '"') { ++i; return true; }
            if (c == '\\' && i + 1 < j.size()) {
                const char e = j[++i];
                s += e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e == 'b' ? '\b' : e == 'f' ? '\f' : e;
                if (e == 'u') { s.pop_back(); s += '?'; i += 4; } // non-ASCII escapes are not needed here
            } else {
                s += c;
            }
        }
        return false;
    };
    ws();
    if (i >= j.size() || j[i] != '{') return false;
    ++i;
    for (;;) {
        ws();
        if (i < j.size() && j[i] == '}') return true;
        std::string key;
        if (!str(key)) return false;
        ws();
        if (i >= j.size() || j[i] != ':') return false;
        ++i;
        ws();
        if (i >= j.size()) return false;
        std::string value;
        if (j[i] == '"') {
            if (!str(value)) return false;
        } else {
            const size_t start = i;
            int depth = 0;
            bool inString = false;
            for (; i < j.size(); ++i) {
                const char c = j[i];
                if (inString) {
                    if (c == '\\') ++i;
                    else if (c == '"') inString = false;
                    continue;
                }
                if (c == '"') inString = true;
                else if (c == '[' || c == '{') ++depth;
                else if (c == ']' || c == '}') { if (depth == 0) break; --depth; }
                else if (c == ',' && depth == 0) break;
            }
            if (depth != 0 || inString) return false;
            size_t end = i;
            while (end > start && (j[end - 1] == ' ' || j[end - 1] == '\t' || j[end - 1] == '\r' || j[end - 1] == '\n'))
                --end;
            value = j.substr(start, end - start);
        }
        out[key] = value;
        ws();
        if (i < j.size() && j[i] == ',') { ++i; continue; }
        if (i < j.size() && j[i] == '}') return true;
        return false;
    }
}

inline bool Number(const std::map<std::string, std::string>& kv, const char* key, double& out) {
    const auto it = kv.find(key);
    if (it == kv.end() || it->second.empty()) return false;
    char* end = nullptr;
    out = std::strtod(it->second.c_str(), &end);
    return end != it->second.c_str() && *end == '\0';
}
inline bool Pair(const std::map<std::string, std::string>& kv, const char* key, int& a, int& b) {
    const auto it = kv.find(key);
    if (it == kv.end() || it->second.size() < 2 || it->second.front() != '[') return false;
    const char* s = it->second.c_str() + 1;
    char* end = nullptr;
    a = static_cast<int>(std::strtol(s, &end, 10));
    if (end == s) return false;
    while (*end == ' ' || *end == ',') ++end;
    const char* s2 = end;
    b = static_cast<int>(std::strtol(s2, &end, 10));
    return end != s2;
}

// "rife-v4.<digits>" with an optional "-lite" / "-heavy" (or ".lite" ...).
inline bool IsRifeV4Id(const std::string& id) {
    const std::string prefix = "rife-v4.";
    if (id.compare(0, prefix.size(), prefix) != 0) return false;
    size_t i = prefix.size();
    const size_t digits = i;
    while (i < id.size() && id[i] >= '0' && id[i] <= '9') ++i;
    if (i == digits) return false;
    const std::string rest = id.substr(i);
    return rest.empty() || rest == "-lite" || rest == "-heavy" || rest == ".lite" || rest == ".heavy";
}

// "rife-v4.25-lite" -> "RIFE 4.25 Lite"
inline std::string DisplayNameFor(const std::string& id) {
    std::string s = "RIFE " + id.substr(6); // after "rife-v"
    for (const char* suffix : {"-lite", ".lite"})
        if (s.size() > 5 && s.compare(s.size() - 5, 5, suffix) == 0) return s.substr(0, s.size() - 5) + " Lite";
    for (const char* suffix : {"-heavy", ".heavy"})
        if (s.size() > 6 && s.compare(s.size() - 6, 6, suffix) == 0) return s.substr(0, s.size() - 6) + " Heavy";
    return s;
}
} // namespace detail

// Returns an empty string on success, otherwise why the sidecar is unusable.
inline std::string ParseModelInfo(const std::string& json, ModelInfo& m) {
    using namespace detail;
    std::map<std::string, std::string> kv;
    if (!TopLevel(json, kv)) return "the model description is not valid JSON";
    double number = 0;
    m.format = Number(kv, "format", number) ? static_cast<int>(number) : 1;
    if (m.format < 1 || m.format > 2)
        return "the model description is format " + std::to_string(m.format) +
               ", newer than this DirectView understands. Update DirectView";
    const auto model = kv.find("model");
    if (model == kv.end() || model->second.empty()) return "the model description has no \"model\" field";
    m.model = model->second;
    if (m.model == "untrained-test-only")
        return "this file was exported with --random-weights for testing and has no trained weights";
    if (m.format == 1 ? m.model != "rife-v4.26" : !IsRifeV4Id(m.model))
        return "this file is \"" + m.model + "\", not a RIFE 4.x frame interpolation model";
    const auto name = kv.find("display_name");
    m.displayName = name != kv.end() && !name->second.empty() ? name->second : DisplayNameFor(m.model);
    const auto precision = kv.find("precision");
    m.precision = precision != kv.end() ? precision->second : "fp32"; // first exports had no field
    if (m.precision != "fp16" && m.precision != "fp32") return "unknown precision \"" + m.precision + "\"";
    if (!Number(kv, "scale", m.scale) || !(m.scale == 1.0 || m.scale == 0.5 || m.scale == 0.25))
        return "missing or unsupported flow scale";

    const auto ts = kv.find("timestep_input");
    m.timestepInput = ts != kv.end() && ts->second != "null" ? ts->second : "";
    if (m.timestepInput.empty() && (!Number(kv, "timestep", m.timestep) || m.timestep != 0.5))
        return "only t = 0.5 (one generated frame per pair) is supported";

    const auto dyn = kv.find("dynamic");
    m.dynamic = m.format >= 2 && dyn != kv.end() && dyn->second == "true";
    const int defaultMultiple = m.scale == 1.0 ? 64 : m.scale == 0.5 ? 128 : 256; // RIFE 4.26 rule
    m.padMultiple = Number(kv, "pad_multiple", number) ? static_cast<int>(number) : (m.dynamic ? 0 : defaultMultiple);
    if (m.padMultiple < 8 || m.padMultiple > 1024 || (m.padMultiple & (m.padMultiple - 1)))
        return "missing or invalid pad multiple";
    if (m.dynamic) {
        m.captureW = m.captureH = m.paddedW = m.paddedH = 0;
        return {};
    }
    if (!Pair(kv, "capture", m.captureW, m.captureH) || m.captureW <= 0 || m.captureH <= 0)
        return "missing capture size";
    if (!Pair(kv, "padded", m.paddedW, m.paddedH) || m.paddedW < m.captureW || m.paddedH < m.captureH)
        return "missing or invalid padded size";
    if (m.paddedW % m.padMultiple || m.paddedH % m.padMultiple)
        return "padded size is not a multiple of " + std::to_string(m.padMultiple);
    return {};
}

// The tensor size the model runs at for a capture of w x h: the fixed export
// size, or the capture rounded up to the pad multiple.
inline void PaddedSize(const ModelInfo& m, int w, int h, int& pw, int& ph) {
    if (!m.dynamic) { pw = m.paddedW; ph = m.paddedH; return; }
    const int k = m.padMultiple > 0 ? m.padMultiple : 64;
    pw = (w + k - 1) / k * k;
    ph = (h + k - 1) / k * k;
}

// Checks the model against the live capture. Precision and flow scale are
// read from the file (TensorRT 11 networks are strongly typed, so they are
// baked into the export) and only shown, never compared with a setting.
inline std::string CheckModelFits(const ModelInfo& m, int captureW, int captureH) {
    if (captureW < 64 || captureH < 64) return "the capture is too small for RIFE";
    if (m.dynamic) {
        if (captureW > 8192 || captureH > 8192) return "the capture is larger than 8192 pixels";
        return {};
    }
    if (m.captureW != captureW || m.captureH != captureH)
        return "the model was exported for " + std::to_string(m.captureW) + "x" + std::to_string(m.captureH) +
               " only, but the capture is " + std::to_string(captureW) + "x" + std::to_string(captureH) +
               ". Re-export it with the current tools/rife/export_onnx.py, which makes one file for every size";
    return {};
}

// One line for the Experimental tab, e.g. "RIFE 4.25 Lite, FP16, flow 1.0".
inline std::string Describe(const ModelInfo& m) {
    std::string s = m.displayName + ", " + (m.Half() ? "FP16" : "FP32") + ", flow " +
                    (m.scale == 1.0 ? "1.0" : m.scale == 0.5 ? "0.5" : "0.25");
    if (!m.dynamic) s += ", " + std::to_string(m.captureW) + "x" + std::to_string(m.captureH) + " only";
    return s;
}

} // namespace rife
