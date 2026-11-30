// Placeholder until the model catalog lands: no default model is shipped yet,
// so the user has to choose a file. The catalog work replaces this body.
#include "NireDefaultModel.h"

std::filesystem::path NireDefaultModelPath(const NireDefaultQuery&, std::string& why) {
    why = "No default upscaler model is installed for this GPU yet. Choose an .onnx or .engine file.";
    return {};
}
