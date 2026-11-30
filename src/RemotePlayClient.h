#pragma once

#include "ControllerState.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

  #include <windows.h>

using RpStringT = std::wstring;

enum class RpState {
    NotPaired,
    Disconnected,
    Pairing,
    Searching,
    Waking,
    Connecting,
    Connected,
    Reconnecting,
};

struct FoundConsole {
    RpStringT name, host, id, firmware;
    bool ps5 = false;
    bool ready = false;
};

struct RpStatus {
    RpState state = RpState::NotPaired;
    bool paired = false;
    bool error = false;
    RpStringT message;
    RpStringT consoleName, host;
    bool discovering = false;
    std::vector<FoundConsole> found;
    double rttMs = 0.0;
    double submitAvgUs = 0.0, submitMaxUs = 0.0;
};

const wchar_t* RpStateName(RpState state);

class RemotePlayClient {
public:
    static constexpr UINT kStatusMessage = WM_APP + 41;

    RemotePlayClient();
    ~RemotePlayClient();
    RemotePlayClient(const RemotePlayClient&) = delete;
    RemotePlayClient& operator=(const RemotePlayClient&) = delete;

    void Start(HWND notifyWindow);
    void Stop();

    void Discover();
    void Pair(const RpStringT& host, const RpStringT& account, const RpStringT& pin);
    void Forget();
    void Connect();
    void Disconnect();
    void SetAutoReconnect(bool enabled);

    void SubmitPad(const PadState& pad);

    RpStatus Status() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
