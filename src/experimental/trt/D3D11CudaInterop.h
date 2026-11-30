#pragma once
// CUDA <-> D3D11 texture sharing without CPU copies (Windows only).
//
// Synchronisation: cudaGraphicsMapResources() orders all previously submitted
// D3D11 work before CUDA work on the stream, and cudaGraphicsUnmapResources()
// orders the stream's CUDA work before any D3D11 work submitted afterwards.
// That is the only sync used; there are no CPU readbacks or stream waits.

#ifdef _WIN32

#include "CudaUtil.h"

#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <cuda_d3d11_interop.h>

#include <vector>

namespace dvtrt {

// The CUDA device that drives the same GPU as the D3D11 device. Throws with a
// clear message when the D3D11 adapter is not an NVIDIA/CUDA GPU (e.g. the app
// is running on an integrated GPU in a laptop).
int CudaDeviceForD3D11(ID3D11Device* device);

// A texture registered with CUDA once, then mapped per frame. Re-create it
// when the underlying texture is recreated (D3DRenderer::ResetVideo).
class RegisteredTexture {
public:
    enum class Access { ReadOnly, WriteDiscard, ReadWrite };
    RegisteredTexture() = default;
    RegisteredTexture(ID3D11Texture2D* texture, Access access);
    ~RegisteredTexture();
    RegisteredTexture(const RegisteredTexture&) = delete;
    RegisteredTexture& operator=(const RegisteredTexture&) = delete;
    RegisteredTexture(RegisteredTexture&& o) noexcept;
    RegisteredTexture& operator=(RegisteredTexture&& o) noexcept;

    ID3D11Texture2D* Texture() const { return texture_; }
    cudaGraphicsResource_t Resource() const { return resource_; }
    bool Valid() const { return resource_ != nullptr; }
private:
    void Release();
    ID3D11Texture2D* texture_ = nullptr; // not owned
    cudaGraphicsResource_t resource_ = nullptr;
};

// Maps a set of registered textures for the lifetime of this object and
// exposes each as a cudaArray_t (mip 0) and a surface object for kernels.
// Construct, enqueue CUDA work on `stream`, then let it go out of scope.
class MappedTextures {
public:
    MappedTextures(std::vector<RegisteredTexture*> textures, cudaStream_t stream);
    ~MappedTextures();
    MappedTextures(const MappedTextures&) = delete;
    MappedTextures& operator=(const MappedTextures&) = delete;

    cudaArray_t Array(size_t i) const { return arrays_[i]; }
    cudaSurfaceObject_t Surface(size_t i) const { return surfaces_[i]; }
private:
    std::vector<cudaGraphicsResource_t> resources_;
    std::vector<cudaArray_t> arrays_;
    std::vector<cudaSurfaceObject_t> surfaces_;
    cudaStream_t stream_ = nullptr;
    bool mapped_ = false;
};

} // namespace dvtrt

#endif
