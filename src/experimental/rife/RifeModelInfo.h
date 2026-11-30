#pragma once
// Reads the "<model>.onnx.json" sidecar written by tools/rife/export_onnx.py
// and checks it against what DirectView needs. Portable and dependency-free
// so it is unit-tested on every platform (tests/RifePacingTests.cpp).
//
// The sidecar is what lets DirectView refuse, with a clear reason, a file
// that is not RIFE v4.26, was exported with untrained test weights, or was
// exported for another capture size, instead of failing inside TensorRT or
// silently running a different model.

#include <cstdlib>
#include <string>

namespace rife {

struct ModelInfo {
    std::string model;      // must be "rife-v4.26"
    std::string precision;  // "fp16" or "fp32"
    double scale = 0.0;     // RIFE flow scale baked into the graph
    double timestep = 0.0;  // 0.5 for 30 -> 60
    int captureW = 0, captureH = 0, paddedW = 0, paddedH = 0;
};

namespace detail {
// Finds `"key"` and returns the position just after the following ':'.
inline size_t ValueAt(const std::string& j, const char* key) {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = j.find(k);
    if (p == std::string::npos) return p;
    p = j.find(':', p + k.size());
    if (p == std::string::npos) return p;
    ++p;
    while (p < j.size() && (j[p] == ' ' || j[p] == '\t' || j[p] == '\r' || j[p] == '\n')) ++p;
    return p;
}
inline bool String(const std::string& j, const char* key, std::string& out) {
    size_t p = ValueAt(j, key);
    if (p == std::string::npos || p >= j.size() || j[p] != '"') return false;
    const size_t e = j.find('"', p + 1);
    if (e == std::string::npos) return false;
    out = j.substr(p + 1, e - p - 1);
    return true;
}
inline bool Number(const std::string& j, const char* key, double& out) {
    size_t p = ValueAt(j, key);
    if (p == std::string::npos || p >= j.size()) return false;
    char* end = nullptr;
    out = std::strtod(j.c_str() + p, &end);
    return end != j.c_str() + p;
}
inline bool Pair(const std::string& j, const char* key, int& a, int& b) {
    size_t p = ValueAt(j, key);
    if (p == std::string::npos || p >= j.size() || j[p] != '[') return false;
    char* end = nullptr;
    const char* s = j.c_str() + p + 1;
    a = static_cast<int>(std::strtol(s, &end, 10));
    if (end == s) return false;
    while (*end == ' ' || *end == ',') ++end;
    const char* s2 = end;
    b = static_cast<int>(std::strtol(s2, &end, 10));
    return end != s2;
}
} // namespace detail

// Returns an empty string on success, otherwise why the sidecar is unusable.
inline std::string ParseModelInfo(const std::string& json, ModelInfo& m) {
    using namespace detail;
    if (!String(json, "model", m.model)) return "the model description has no \"model\" field";
    if (m.model == "untrained-test-only")
        return "this file was exported with --random-weights for testing and has no trained weights";
    if (m.model != "rife-v4.26")
        return "this file is \"" + m.model + "\", not RIFE v4.26";
    if (!String(json, "precision", m.precision)) m.precision = "fp32"; // first exports had no field
    if (m.precision != "fp16" && m.precision != "fp32") return "unknown precision \"" + m.precision + "\"";
    if (!Number(json, "scale", m.scale) || !(m.scale == 1.0 || m.scale == 0.5))
        return "missing or unsupported flow scale";
    if (!Number(json, "timestep", m.timestep) || m.timestep != 0.5)
        return "only t = 0.5 (one generated frame per pair) is supported";
    if (!Pair(json, "capture", m.captureW, m.captureH) || m.captureW <= 0 || m.captureH <= 0)
        return "missing capture size";
    if (!Pair(json, "padded", m.paddedW, m.paddedH) || m.paddedW < m.captureW || m.paddedH < m.captureH)
        return "missing or invalid padded size";
    const int mult = m.scale == 0.5 ? 128 : 64;
    if (m.paddedW % mult || m.paddedH % mult) return "padded size is not a multiple of " + std::to_string(mult);
    return {};
}

// Checks the model against the live capture and the user's settings.
// Precision and flow scale are baked into the exported file (TensorRT 11
// networks are strongly typed), so a mismatch is reported, never ignored.
inline std::string CheckModelFits(const ModelInfo& m, int captureW, int captureH,
                                  bool wantFp16, double wantScale) {
    if (m.captureW != captureW || m.captureH != captureH)
        return "the model was exported for " + std::to_string(m.captureW) + "x" + std::to_string(m.captureH) +
               " but the capture is " + std::to_string(captureW) + "x" + std::to_string(captureH) +
               ". Export one with: export_onnx.py --width " + std::to_string(captureW) + " --height " +
               std::to_string(captureH);
    if ((m.precision == "fp16") != wantFp16)
        return std::string("the selected file is ") + (m.precision == "fp16" ? "FP16" : "FP32") +
               " but Precision is set to " + (wantFp16 ? "FP16" : "FP32") +
               ". Precision comes from the export (--precision); pick the matching file or setting";
    if (m.scale != wantScale)
        return "the selected file uses flow scale " + std::string(m.scale == 0.5 ? "0.5" : "1.0") +
               " but Flow scale is set to " + (wantScale == 0.5 ? "0.5" : "1.0") +
               ". Flow scale comes from the export (--scale); pick the matching file or setting";
    return {};
}

} // namespace rife
