#pragma once
// CUDA <-> D3D11 texture sharing without CPU copies (Windows only).
//
// Synchronisation: cudaGraphicsMapResources() orders all previously submitted
// D3D11 work before CUDA work on the stream, and cudaGraphicsUnmapResources()
// orders the stream's CUDA work before any D3D11 work submitted afterwards.
// That is the only sync used; there are no CPU readbacks or stream waits.
//
// Threads: every interop call here (register, unregister, map, unmap) holds
// the D3D11 device's API lock (D3D11ApiLock.h). The driver uses the immediate
// context inside those calls without locking it, and RIFE maps on its worker
// thread while the render thread presents; unlocked, that corrupts the context
// and hangs the GPU (TDR).

#ifdef _WIN32

#include "CudaUtil.h"
#include "D3D11ApiLock.h"

#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <cuda_d3d11_interop.h>
#include <wrl/client.h>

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
    // The texture's device API lock, held around every interop call.
    ID3D11Multithread* ApiLock() const { return lock_.Get(); }
    bool Valid() const { return resource_ != nullptr; }
private:
    void Release();
    ID3D11Texture2D* texture_ = nullptr; // not owned
    cudaGraphicsResource_t resource_ = nullptr;
    Microsoft::WRL::ComPtr<ID3D11Multithread> lock_;
};

// Maps a set of registered textures for the lifetime of this object and
// exposes each (mip 0) as a surface object for kernels.
// Construct, enqueue CUDA work on `stream`, then let it go out of scope.
// All textures must belong to the same D3D11 device.
class MappedTextures {
public:
    MappedTextures(std::vector<RegisteredTexture*> textures, cudaStream_t stream);
    ~MappedTextures();
    MappedTextures(const MappedTextures&) = delete;
    MappedTextures& operator=(const MappedTextures&) = delete;

    cudaSurfaceObject_t Surface(size_t i) const { return surfaces_[i]; }
private:
    std::vector<cudaGraphicsResource_t> resources_;
    std::vector<cudaSurfaceObject_t> surfaces_;
    cudaStream_t stream_ = nullptr;
    Microsoft::WRL::ComPtr<ID3D11Multithread> lock_; // the first texture's device
    bool mapped_ = false;
};

} // namespace dvtrt

#endif
