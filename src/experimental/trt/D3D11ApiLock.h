#pragma once
// The Direct3D 11 device's own API lock, held around CUDA graphics interop.
//
// cudaGraphicsD3D11RegisterResource, cudaGraphicsUnregisterResource,
// cudaGraphicsMapResources and cudaGraphicsUnmapResources use the device's
// immediate context inside the NVIDIA driver without taking the D3D11
// runtime's lock. If another thread uses that context at the same moment
// (the render thread drawing and presenting while the RIFE worker maps, or
// Media Foundation's decoder threads while NIRE maps), the context gets
// corrupted and the GPU hangs: a TDR, DXGI_ERROR_DEVICE_HUNG on the next
// Present and cudaErrorUnknown from the next map. Holding the lock that every
// D3D11 call already takes (multithread protection is on) makes the two
// exclusive. See tests/D3D11InteropLockTests.cpp.
//
// Lock order is always "D3D11 lock, then CUDA", and the lock is only held for
// the interop call itself. D3D11 never uses a texture while CUDA has it mapped
// (RIFE waits for its job before the render thread touches a texture again;
// NIRE maps and unmaps on the render thread), so no queued D3D11 work waits on
// an unmap that needs this lock, and a render thread blocked in Present while
// holding it only delays the worker by a frame at most.

#ifdef _WIN32

#include <windows.h>
#include <d3d11_4.h>
#include <wrl/client.h>

namespace dvtrt {

// The API lock of the device that owns `resource`, or null when the device
// has none. Turns multithread protection on if it is off: without it, D3D11
// calls on other threads don't take the lock and holding it excludes nothing.
inline Microsoft::WRL::ComPtr<ID3D11Multithread> D3D11ApiLockFor(ID3D11DeviceChild* resource) {
    Microsoft::WRL::ComPtr<ID3D11Multithread> lock;
    if (!resource) return lock;
    Microsoft::WRL::ComPtr<ID3D11Device> device;
    resource->GetDevice(&device);
    if (!device) return lock;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> context;
    device->GetImmediateContext(&context);
    if (!context || FAILED(context.As(&lock))) {
        lock.Reset();
        if (FAILED(device.As(&lock))) return nullptr;
    }
    if (!lock->GetMultithreadProtected()) lock->SetMultithreadProtected(TRUE);
    return lock;
}

// Holds the lock for its scope (re-entrant on the owning thread, released on
// exceptions). A null lock is a no-op.
class D3D11ApiLock {
public:
    explicit D3D11ApiLock(ID3D11Multithread* lock) : lock_(lock) {
        if (lock_) lock_->Enter();
    }
    ~D3D11ApiLock() {
        if (lock_) lock_->Leave();
    }
    D3D11ApiLock(const D3D11ApiLock&) = delete;
    D3D11ApiLock& operator=(const D3D11ApiLock&) = delete;

private:
    ID3D11Multithread* lock_;
};

} // namespace dvtrt

#endif
