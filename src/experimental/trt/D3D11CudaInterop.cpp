#ifdef _WIN32
#include "D3D11CudaInterop.h"

#include <wrl/client.h>

#include <string>
#include <utility>

namespace dvtrt {

int CudaDeviceForD3D11(ID3D11Device* device) {
    Microsoft::WRL::ComPtr<IDXGIDevice> dxgi;
    Microsoft::WRL::ComPtr<IDXGIAdapter> adapter;
    if (!device || FAILED(device->QueryInterface(IID_PPV_ARGS(&dxgi))) || FAILED(dxgi->GetAdapter(&adapter)))
        throw TrtError("Could not query the Direct3D 11 adapter.");
    int cudaDevice = -1;
    const cudaError_t status = cudaD3D11GetDevice(&cudaDevice, adapter.Get());
    if (status != cudaSuccess || cudaDevice < 0) {
        cudaGetLastError();
        DXGI_ADAPTER_DESC desc{};
        adapter->GetDesc(&desc);
        const std::string name = dvlog::Utf8(desc.Description);
        throw TrtError("DirectView is rendering on \"" + name +
                       "\", which is not a CUDA (NVIDIA) GPU. Set DirectView to use the NVIDIA GPU in "
                       "Windows Settings > System > Display > Graphics, then restart it.");
    }
    return cudaDevice;
}

RegisteredTexture::RegisteredTexture(ID3D11Texture2D* texture, Access access)
    : texture_(texture), lock_(D3D11ApiLockFor(texture)) {
    const unsigned flags = access == Access::ReadOnly       ? cudaGraphicsMapFlagsReadOnly
                         : access == Access::WriteDiscard   ? cudaGraphicsMapFlagsWriteDiscard
                                                            : cudaGraphicsMapFlagsNone;
    D3D11ApiLock hold(lock_.Get());
    CudaCheck(cudaGraphicsD3D11RegisterResource(&resource_, texture, cudaGraphicsRegisterFlagsSurfaceLoadStore),
              "Register D3D11 texture with CUDA");
    const cudaError_t set = cudaGraphicsResourceSetMapFlags(resource_, flags);
    if (set != cudaSuccess) {
        cudaGraphicsUnregisterResource(resource_); // the destructor doesn't run when the constructor throws
        resource_ = nullptr;
        CudaCheck(set, "cudaGraphicsResourceSetMapFlags");
    }
}

RegisteredTexture::~RegisteredTexture() { Release(); }

RegisteredTexture::RegisteredTexture(RegisteredTexture&& o) noexcept
    : texture_(o.texture_), resource_(o.resource_), lock_(std::move(o.lock_)) {
    o.texture_ = nullptr; o.resource_ = nullptr;
}
RegisteredTexture& RegisteredTexture::operator=(RegisteredTexture&& o) noexcept {
    if (this != &o) {
        Release();
        texture_ = o.texture_; resource_ = o.resource_; lock_ = std::move(o.lock_);
        o.texture_ = nullptr; o.resource_ = nullptr;
    }
    return *this;
}
void RegisteredTexture::Release() {
    if (resource_) {
        D3D11ApiLock hold(lock_.Get());
        cudaGraphicsUnregisterResource(resource_);
    }
    resource_ = nullptr;
    texture_ = nullptr;
    lock_.Reset();
}

MappedTextures::MappedTextures(std::vector<RegisteredTexture*> textures, cudaStream_t stream) : stream_(stream) {
    for (auto* t : textures) {
        if (!t || !t->Valid()) throw TrtError("Texture is not registered with CUDA.");
        resources_.push_back(t->Resource());
        if (!lock_) lock_ = t->ApiLock();
    }
    {
        D3D11ApiLock hold(lock_.Get());
        CudaCheck(cudaGraphicsMapResources(static_cast<int>(resources_.size()), resources_.data(), stream),
                  "Map D3D11 textures for CUDA");
    }
    mapped_ = true;
    try {
        for (auto r : resources_) {
            cudaArray_t array = nullptr;
            CudaCheck(cudaGraphicsSubResourceGetMappedArray(&array, r, 0, 0), "Get mapped texture array");
            cudaResourceDesc desc{};
            desc.resType = cudaResourceTypeArray;
            desc.res.array.array = array;
            cudaSurfaceObject_t surface = 0;
            CudaCheck(cudaCreateSurfaceObject(&surface, &desc), "cudaCreateSurfaceObject");
            surfaces_.push_back(surface);
        }
    } catch (...) {
        for (auto s : surfaces_) cudaDestroySurfaceObject(s);
        D3D11ApiLock hold(lock_.Get());
        cudaGraphicsUnmapResources(static_cast<int>(resources_.size()), resources_.data(), stream_);
        throw;
    }
}

MappedTextures::~MappedTextures() {
    for (auto s : surfaces_) cudaDestroySurfaceObject(s);
    if (mapped_) {
        D3D11ApiLock hold(lock_.Get());
        cudaGraphicsUnmapResources(static_cast<int>(resources_.size()), resources_.data(), stream_);
    }
}

} // namespace dvtrt
#endif
