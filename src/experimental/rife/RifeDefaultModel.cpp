// Placeholder: no default RIFE model ships with this build yet. The model
// catalog (picked per GPU tier) replaces this body.
#include "RifeDefaultModel.h"

std::filesystem::path RifeDefaultModelPath(const RifeDefaultQuery&, std::string& why) {
    why = "Choose a RIFE .onnx file (made with tools/rife/export_onnx.py, see docs/RIFE-FRAME-GENERATION.md). "
          "This build has no default model.";
    return {};
}
