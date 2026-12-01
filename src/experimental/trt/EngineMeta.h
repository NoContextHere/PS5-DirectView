#pragma once
// The "<engine>.json" sidecar written next to every TensorRT engine, by the
// app (TrtBuilder) and by tools/nire/nire/trt_utils.py. Engines are not
// portable between TensorRT versions or GPU architectures; the sidecar lets a
// mismatch be explained before TensorRT fails with an opaque error.
//
// Text only and portable, so it is unit-tested without TensorRT
// (tests/NireTests.cpp); TrtEngine.cpp does the file I/O.

#include "../MiniJson.h"

#include <string>

namespace dvtrt {

struct EngineMeta {
    int trtMajor = 0, trtMinor = 0, trtPatch = 0;
    int computeMajor = 0, computeMinor = 0;
    std::string gpuName;
    std::string source;      // ONNX path the engine was built from
};

// False when the text is not a JSON object with a whole-number
// "tensorrt_major". Other missing fields keep their EngineMeta defaults;
// unknown fields (the Python tool adds some) are ignored.
inline bool ParseEngineMeta(const std::string& text, EngineMeta& out) {
    minijson::Value j;
    std::string error;
    if (!minijson::Parse(text, j, error) || !j.IsObject()) return false;
    EngineMeta m;
    if (!minijson::ToInt(j.Get("tensorrt_major"), m.trtMajor)) return false;
    minijson::ToInt(j.Get("tensorrt_minor"), m.trtMinor);
    minijson::ToInt(j.Get("tensorrt_patch"), m.trtPatch);
    minijson::ToInt(j.Get("compute_major"), m.computeMajor);
    minijson::ToInt(j.Get("compute_minor"), m.computeMinor);
    m.gpuName = j.StringOr("gpu_name");
    m.source = j.StringOr("source");
    out = std::move(m);
    return true;
}

inline std::string FormatEngineMeta(const EngineMeta& m) {
    return "{\n"
           "  \"tensorrt_major\": " + std::to_string(m.trtMajor) + ",\n"
           "  \"tensorrt_minor\": " + std::to_string(m.trtMinor) + ",\n"
           "  \"tensorrt_patch\": " + std::to_string(m.trtPatch) + ",\n"
           "  \"compute_major\": " + std::to_string(m.computeMajor) + ",\n"
           "  \"compute_minor\": " + std::to_string(m.computeMinor) + ",\n"
           "  \"gpu_name\": " + minijson::Quote(m.gpuName) + ",\n"
           "  \"source\": " + minijson::Quote(m.source) + "\n"
           "}\n";
}

} // namespace dvtrt
