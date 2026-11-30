#pragma once
// Which upscaler to load when the user has not chosen a file ("default for
// this GPU"). NIRE calls this on the first captured frame, when the capture
// size is known, and loads the result exactly like a user-picked .onnx.
// A user-picked file always wins; this is only asked when the path is empty.
//
// The choice itself (which shipped model suits which GPU) belongs to the model
// catalog (src/experimental/ModelCatalog.h); only NireDefaultModel.cpp knows
// about it, so the catalog can change without touching the NIRE stage.

#include <cstddef>
#include <filesystem>
#include <string>

struct NireDefaultQuery {
    int computeMajor = 0, computeMinor = 0; // CUDA compute capability, e.g. 7.5 for an RTX 2070 Super
    int smCount = 0;                        // streaming multiprocessors (tells a 4060 from a 4090)
    std::size_t totalVramBytes = 0;
    std::string gpuName;                    // e.g. "NVIDIA GeForce RTX 2070 SUPER"
    int captureWidth = 0, captureHeight = 0;
};

// Returns the model file to load, or an empty path with `why` set to a
// one-line reason shown in the Experimental tab.
std::filesystem::path NireDefaultModelPath(const NireDefaultQuery& query, std::string& why);
