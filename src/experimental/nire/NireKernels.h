#pragma once
// NIRE's own pack / unpack kernels (the shared ones in trt/ImageKernels stay
// as they are for RIFE). On top of the shared ones these handle:
//   * padding: the input region may run past the captured image; those pixels
//     repeat the edge, so a model that needs sizes in multiples of 4 or 8 can
//     run on any capture size,
//   * the model's conventions: RGB or BGR channel order and the value range
//     (0..1, 0..255, -1..1, ...) as a scale + bias,
//   * resampling the model's output to a different size (for example a x2
//     model on 1440p: 5120x2880 -> 3840x2160) with an antialiased tent filter,
//     fused into the unpack so there is no extra pass or buffer.
// Everything runs on the caller's stream; nothing touches the CPU.

#include "../trt/ImageKernels.h" // dvtrt::TensorType
#include "NireResample.h"        // nire::UnpackMap and the per-pixel filter

#include <cuda_runtime_api.h>

namespace nire {

struct Conventions {
    float scale = 1.0f, bias = 0.0f; // pack: tensor = pixel01 * scale + bias; unpack: pixel01 = tensor * scale + bias
    bool bgr = false;                // tensor channel 0 is blue
};

// Reads input pixels [x0, x0+w) x [y0, y0+h) of a BGRA8 surface that is
// srcW x srcH (pixels past the right/bottom edge repeat the edge) and writes a
// planar 3 x h x w tensor.
cudaError_t PackInput(cudaSurfaceObject_t src, int srcW, int srcH, int x0, int y0, int w, int h,
                      void* dst, dvtrt::TensorType type, Conventions c, cudaStream_t stream);

// Writes destination pixels [dstX0, dstX1) x [dstY0, dstY1) to a BGRA8 surface.
// When native == dest size the tensor is copied 1:1; otherwise each pixel is
// filtered from the native image (nire::ResamplePixel). Taps never leave the
// tensor or the valid image.
cudaError_t UnpackOutput(const void* src, dvtrt::TensorType type, const UnpackMap& map, Conventions c,
                         cudaSurfaceObject_t dst, cudaStream_t stream);

} // namespace nire
