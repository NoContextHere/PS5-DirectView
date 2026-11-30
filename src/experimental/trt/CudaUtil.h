#pragma once
// Small CUDA helpers shared by the experimental neural stages (NIRE, RIFE).
// Only compiled when DIRECTVIEW_ENABLE_NIRE or DIRECTVIEW_ENABLE_RIFE is ON.

#include <cuda_runtime_api.h>

#include "Log.h"

#include <atomic>
#include <stdexcept>
#include <string>

namespace dvtrt {

// Every TrtError lands in the DirectView log (some are caught and handled,
// e.g. "engine too big, switch to tiling", hence a warning). Rate-limited so a
// per-frame failure can't flood the log.
inline void LogTrtError(const std::string& message, bool outOfMemory) {
    static std::atomic<unsigned> count{0};
    const unsigned n = ++count;
    if (n <= 50 || n % 100 == 0)
        LOG_WARN("trt", "TrtError #%u%s: %s", n, outOfMemory ? " (GPU out of memory)" : "", message.c_str());
}

// Thrown for any CUDA/TensorRT failure. what() is meant to be shown to the user.
class TrtError : public std::runtime_error {
public:
    explicit TrtError(const std::string& message, bool outOfMemory = false)
        : std::runtime_error(message), outOfMemory_(outOfMemory) { LogTrtError(message, outOfMemory); }
    bool OutOfMemory() const { return outOfMemory_; }
private:
    bool outOfMemory_ = false;
};

inline void CudaCheck(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return;
    std::string message = std::string(what) + ": " + cudaGetErrorName(status) + " (" + cudaGetErrorString(status) + ")";
    if (status == cudaErrorMemoryAllocation) message += ". The GPU is out of memory; try tiling or a smaller model.";
    cudaGetLastError(); // clear sticky-free errors so later calls are not poisoned
    throw TrtError(message, status == cudaErrorMemoryAllocation);
}

// Owning device allocation, reused across frames.
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() { Reset(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(o.ptr_), bytes_(o.bytes_) { o.ptr_ = nullptr; o.bytes_ = 0; }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) { Reset(); ptr_ = o.ptr_; bytes_ = o.bytes_; o.ptr_ = nullptr; o.bytes_ = 0; }
        return *this;
    }
    // Grows only; never reallocates when the current allocation is big enough.
    void Ensure(size_t bytes, const char* what) {
        if (bytes <= bytes_) return;
        Reset();
        CudaCheck(cudaMalloc(&ptr_, bytes), what);
        bytes_ = bytes;
    }
    void Reset() { if (ptr_) cudaFree(ptr_); ptr_ = nullptr; bytes_ = 0; }
    void* Get() const { return ptr_; }
    size_t Bytes() const { return bytes_; }
private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

class CudaStream {
public:
    CudaStream() { CudaCheck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate"); }
    ~CudaStream() { if (stream_) cudaStreamDestroy(stream_); }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    cudaStream_t Get() const { return stream_; }
private:
    cudaStream_t stream_ = nullptr;
};

// Non-blocking GPU timing. Begin()/End() record events on the stream; Poll()
// reads back finished pairs without ever waiting on the GPU, so measuring
// never adds a sync point to the frame. Results arrive a frame or two late.
class GpuTimerRing {
public:
    static constexpr int kSlots = 8;
    GpuTimerRing() {
        for (auto& s : slots_) {
            CudaCheck(cudaEventCreate(&s.begin), "cudaEventCreate");
            CudaCheck(cudaEventCreate(&s.end), "cudaEventCreate");
        }
    }
    ~GpuTimerRing() { for (auto& s : slots_) { cudaEventDestroy(s.begin); cudaEventDestroy(s.end); } }
    GpuTimerRing(const GpuTimerRing&) = delete;
    GpuTimerRing& operator=(const GpuTimerRing&) = delete;

    // Returns false (and records nothing) when every slot is still in flight.
    bool Begin(cudaStream_t stream) {
        Slot& s = slots_[head_];
        if (s.pending) return false;
        cudaEventRecord(s.begin, stream);
        open_ = true;
        return true;
    }
    void End(cudaStream_t stream) {
        if (!open_) return;
        Slot& s = slots_[head_];
        cudaEventRecord(s.end, stream);
        s.pending = true;
        open_ = false;
        head_ = (head_ + 1) % kSlots;
    }
    // Calls fn(milliseconds) for each finished measurement, oldest first.
    template <typename Fn> void Poll(Fn&& fn) {
        for (int i = 0; i < kSlots; ++i) {
            Slot& s = slots_[tail_];
            if (!s.pending) break;
            if (cudaEventQuery(s.end) != cudaSuccess) { cudaGetLastError(); break; }
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, s.begin, s.end) == cudaSuccess) fn(static_cast<double>(ms));
            s.pending = false;
            tail_ = (tail_ + 1) % kSlots;
        }
    }
private:
    struct Slot { cudaEvent_t begin = nullptr, end = nullptr; bool pending = false; };
    Slot slots_[kSlots];
    int head_ = 0, tail_ = 0;
    bool open_ = false;
};

} // namespace dvtrt
