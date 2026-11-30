#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

  #include <windows.h>
  #include <mfobjects.h>
  #include <mfapi.h>
  #include <mfidl.h>
  #include <wrl/client.h>

struct VideoDevice {
    std::wstring name;
    std::wstring symbolicLink;
};

std::vector<VideoDevice> EnumerateVideoDevices();

enum class PixelFormat { BGRA, YUY2, NV12 };

struct FrameFormat {
    PixelFormat pixel = PixelFormat::BGRA;
    unsigned width = 0;
    unsigned height = 0;
    unsigned codedHeight = 0;
    long stride = 0;
    double fps = 0.0;
    bool bt709 = true;
    bool fullRange = false;
};


struct VideoFrame {
    Microsoft::WRL::ComPtr<IMFSample> sample;
    Microsoft::WRL::ComPtr<IMFMediaBuffer> buffer;
    FrameFormat format;
    LONGLONG sampleTime = 0;
    LONGLONG receiveTime = 0;
    std::uint64_t sequence = 0;
};


class LatestFrame {
public:
    void Publish(VideoFrame&& frame);
    bool Consume(VideoFrame& destination);
    void Clear();

private:
    std::mutex mutex_;
    VideoFrame latest_;
    std::uint64_t nextSequence_ = 0;
};


class CaptureService {
public:
    explicit CaptureService(HANDLE frameEvent);
    ~CaptureService();
    CaptureService(const CaptureService&) = delete;
    CaptureService& operator=(const CaptureService&) = delete;

    void SetDeviceManager(IMFDXGIDeviceManager* manager) { deviceManager_ = manager; }
    void Start(std::wstring deviceSymbolicLink);
    void Stop();
    bool TryConsume(VideoFrame& out) { return latest_.Consume(out); }
    std::wstring Status() const;
    std::wstring Signal() const;
    std::uint64_t FramesReceived() const { return framesReceived_.load(); }
    bool Running() const { return running_.load(); }

private:
    void Worker(std::wstring deviceSymbolicLink);
    void SetStatus(const std::wstring& value);
    void SetSignal(const std::wstring& value);
    std::wstring signal_;

    HANDLE frameEvent_ = nullptr;
    Microsoft::WRL::ComPtr<IMFDXGIDeviceManager> deviceManager_;
    LatestFrame latest_;
    mutable std::mutex statusMutex_;
    std::wstring status_ = L"Select a capture device from the Capture menu.";
    std::thread worker_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> running_{false};
    std::atomic<std::uint64_t> framesReceived_{0};
};

