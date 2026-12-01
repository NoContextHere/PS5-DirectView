#include "Audio.h"
#include "AudioSync.h"
#include "Capture.h"
#include "CrashHandler.h"
#include "Diagnostics.h"
#include "Log.h"
#include "InputManager.h"
#include "RemotePlayClient.h"
#include "Renderer.h"
#include "Ui.h"
#include "experimental/nire/NireStage.h"
#include "experimental/rife/RifeStage.h"

#include <windows.h>
#include <windowsx.h>
#include <commdlg.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <mfapi.h>
#include <mfidl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cwchar>
#include <cwctype>
#include <deque>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr UINT_PTR kStatusTimer = 1;
constexpr float kSharpLevels[] = {0.0f, 0.3f, 0.6f, 1.0f};
constexpr wchar_t kRegistryKey[] = L"Software\\PS5DirectView";

// Writes the crash report and builds the text shown in the fatal-error box.
std::wstring FatalErrorText(const char* what) {
    const std::wstring report = dvcrash::ReportFatal(what);
    return dvlog::Wide(what ? what : "") + L"\n\nA crash report and dump were saved:\n" + report +
           L"\n\nSession log:\n" + dvlog::CurrentLogPath();
}

constexpr wchar_t kVideoFileFilter[] =
    L"Video files (*.mp4;*.mov;*.wmv;*.mkv)\0*.mp4;*.mov;*.wmv;*.mkv\0All files\0*.*\0";

const char* StageStateName(StageState state) {
    switch (state) {
        case StageState::Unavailable: return "unavailable";
        case StageState::Off: return "off";
        case StageState::Loading: return "loading";
        case StageState::Running: return "running";
        case StageState::Fallback: return "fallback (passing frames through)";
        case StageState::Error: return "ERROR";
    }
    return "?";
}

// What the 1 Hz timer last logged for a stage, so only changes are logged.
struct StageLogState {
    bool seen = false;
    StageState state = StageState::Unavailable;
    std::wstring detail, engineState, backend;
};

void LogStageChange(const char* tag, const StageStatus& st, StageLogState& last) {
    if (last.seen && st.state == last.state && st.detail == last.detail &&
        st.engineState == last.engineState && st.backend == last.backend) return;
    const dvlog::Level level = st.state == StageState::Error ? dvlog::Level::Error
                             : st.state == StageState::Fallback ? dvlog::Level::Warn
                             : dvlog::Level::Info;
    DV_LOG(level, tag, "State: %s | %s%s%s%s%s", StageStateName(st.state), dvlog::Utf8(st.detail).c_str(),
           st.backend.empty() ? "" : " | backend: ", dvlog::Utf8(st.backend).c_str(),
           st.engineState.empty() ? "" : " | engine: ", dvlog::Utf8(st.engineState).c_str());
    if (st.inWidth && (st.state == StageState::Running || st.state == StageState::Fallback))
        LOG_INFO(tag, "Resolution %ux%u -> %ux%u", st.inWidth, st.inHeight, st.outWidth, st.outHeight);
    last.seen = true;
    last.state = st.state;
    last.detail = st.detail;
    last.engineState = st.engineState;
    last.backend = st.backend;
}

std::wstring Lower(std::wstring text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](wchar_t c) { return static_cast<wchar_t>(std::towlower(c)); });
    return text;
}

bool Contains(const std::wstring& haystack, const wchar_t* needle) {
    return haystack.find(needle) != std::wstring::npos;
}

// Higher = more likely to be the PS5 HDMI capture card. USB capture cards
// (MS2109/MS2130 "USB Video", Elgato, AVerMedia, UGREEN...) win; built-in
// webcams, IR cameras and virtual cameras are pushed to the bottom.
int CaptureDeviceScore(const VideoDevice& device) {
    const std::wstring name = Lower(device.name);
    const std::wstring link = Lower(device.symbolicLink);
    int score = 0;
    static const wchar_t* kCapture[] = {
        L"usb video", L"capture", L"hdmi", L"cam link", L"elgato", L"avermedia",
        L"live gamer", L"ugreen", L"hagibis", L"macrosilicon", L"ms2109", L"ms2130",
        L"game", L"video grabber", L"usb3", L"uvc", L"4k", L"razer ripsaw",
    };
    static const wchar_t* kNotCapture[] = {
        L"integrated", L"webcam", L"web cam", L"facetime", L"ir camera", L"infrared",
        L"virtual", L"obs", L"droidcam", L"snap camera", L"broadcast", L"iriun",
        L"front", L"rear", L"hd camera", L"hd user facing", L"windows hello",
    };
    for (const auto* word : kCapture) if (Contains(name, word)) score += 100;
    for (const auto* word : kNotCapture) if (Contains(name, word)) score -= 200;
    if (link.starts_with(L"\\\\?\\usb#")) score += 20; // physically on USB
    return score;
}

// ---------------------------------------------------------------- registry

DWORD LoadDword(const wchar_t* name, DWORD fallback) {
    DWORD value = 0, size = sizeof(value);
    return RegGetValueW(HKEY_CURRENT_USER, kRegistryKey, name, RRF_RT_REG_DWORD,
                        nullptr, &value, &size) == ERROR_SUCCESS ? value : fallback;
}

void SaveDword(const wchar_t* name, DWORD value) {
    RegSetKeyValueW(HKEY_CURRENT_USER, kRegistryKey, name, REG_DWORD, &value, sizeof(value));
}

std::wstring ReadRegString(const wchar_t* name) {
    wchar_t buffer[2048]{};
    DWORD size = sizeof(buffer);
    if (RegGetValueW(HKEY_CURRENT_USER, kRegistryKey, name, RRF_RT_REG_SZ,
                     nullptr, buffer, &size) != ERROR_SUCCESS) return {};
    return buffer;
}

void WriteRegString(const wchar_t* name, const std::wstring& value) {
    RegSetKeyValueW(HKEY_CURRENT_USER, kRegistryKey, name, REG_SZ, value.c_str(),
                    static_cast<DWORD>((value.size() + 1) * sizeof(wchar_t)));
}

Settings LoadSettings() {
    Settings s;
    s.sharpLevel = static_cast<int>(std::min<DWORD>(LoadDword(L"Sharpening", 2), 3));
    s.rangeMode = static_cast<int>(std::min<DWORD>(LoadDword(L"Range", 0), 2));
    s.vsync = LoadDword(L"VSync", 0) != 0;
    s.audioEnabled = LoadDword(L"Audio", 1) != 0;
    s.audioOutput = ReadRegString(L"AudioOutput");
    s.volume = static_cast<int>(std::min<DWORD>(LoadDword(L"Volume", 100), 100));
    s.muted = LoadDword(L"Muted", 0) != 0;
    s.hud = LoadDword(L"Hud", 0) != 0;
    s.cleanView = LoadDword(L"CleanView", 0) != 0;
    s.crosshair = LoadDword(L"Crosshair", 0) != 0;
    s.crossStyle = static_cast<int>(std::min<DWORD>(LoadDword(L"CrossStyle", 0), 3));
    s.crossColor = static_cast<int>(std::min<DWORD>(LoadDword(L"CrossColor", 0), 5));
    s.crossSize = static_cast<int>(std::clamp<DWORD>(LoadDword(L"CrossSize", 14), 4, 48));
    s.overlayImage = ReadRegString(L"OverlayImage");
    s.overlayPos = static_cast<int>(std::min<DWORD>(LoadDword(L"OverlayPos", 0), 4));
    s.overlayScale = static_cast<int>(std::clamp<DWORD>(LoadDword(L"OverlayScale", 25), 5, 100));
    s.overlayOpacity = static_cast<int>(std::clamp<DWORD>(LoadDword(L"OverlayOpacity", 100), 5, 100));
    s.alwaysOnTop = LoadDword(L"AlwaysOnTop", 0) != 0;
    s.fsrUpscaling = LoadDword(L"FsrUpscaling", 0) != 0;
    s.capture.width = LoadDword(L"CaptureWidth", 0);
    s.capture.height = LoadDword(L"CaptureHeight", 0);
    s.capture.fpsMilli = LoadDword(L"CaptureFps", 0); // frames per 1000 s: 60 fps = 60000
    s.capture = capmode::Sanitize(s.capture);
    s.input = LoadInputSettings();
    // Experimental options persist; the on/off switches deliberately don't,
    // so a misbehaving stage can never trap the app at startup.
    s.nire.enginePath = ReadRegString(L"NireEngine");
    s.nire.outputSize = static_cast<int>(LoadDword(L"NireOutputSize", 1));
    s.nire.tileMode = static_cast<int>(LoadDword(L"NireTileMode", 0));
    s.nire.tileSize = static_cast<int>(LoadDword(L"NireTileSize", 512));
    s.nire.tileOverlap = static_cast<int>(LoadDword(L"NireTileOverlap", 32));
    s.nire.temporal = false; // NIRE-T1 isn't built yet; the switch is hidden (old saved values are ignored)
    s.nire.showTimings = LoadDword(L"NireShowTimings", 1) != 0;
    s.nire.Clamp();
    s.rife.enginePath = ReadRegString(L"RifeEngine");
    s.rife.backend = RifeOrtBackendAvailable() ? static_cast<int>(LoadDword(L"RifeBackend", 0)) : 0;
    s.rife.multiplier = static_cast<int>(LoadDword(L"RifeMultiplier", 2));
    s.rife.pacing = static_cast<int>(LoadDword(L"RifePacing", 0));
    s.rife.sceneChangeFallback = LoadDword(L"RifeSceneFallback", 1) != 0;
    s.rife.protectStatic = LoadDword(L"RifeProtectStatic", 1) != 0;
    s.rife.showTimings = LoadDword(L"RifeShowTimings", 1) != 0;
    s.rife.syncAudio = LoadDword(L"RifeSyncAudio", 0) != 0;
    s.rife.Clamp();
    return s;
}

void SaveSettings(const Settings& s) {
    SaveDword(L"Sharpening", s.sharpLevel);
    SaveDword(L"Range", s.rangeMode);
    SaveDword(L"VSync", s.vsync);
    SaveDword(L"Audio", s.audioEnabled);
    WriteRegString(L"AudioOutput", s.audioOutput);
    SaveDword(L"Volume", s.volume);
    SaveDword(L"Muted", s.muted);
    SaveDword(L"Hud", s.hud);
    SaveDword(L"CleanView", s.cleanView);
    SaveDword(L"Crosshair", s.crosshair);
    SaveDword(L"CrossStyle", s.crossStyle);
    SaveDword(L"CrossColor", s.crossColor);
    SaveDword(L"CrossSize", s.crossSize);
    WriteRegString(L"OverlayImage", s.overlayImage);
    SaveDword(L"OverlayPos", s.overlayPos);
    SaveDword(L"OverlayScale", s.overlayScale);
    SaveDword(L"OverlayOpacity", s.overlayOpacity);
    SaveDword(L"AlwaysOnTop", s.alwaysOnTop);
    SaveDword(L"FsrUpscaling", s.fsrUpscaling);
    SaveDword(L"CaptureWidth", s.capture.width);
    SaveDword(L"CaptureHeight", s.capture.height);
    SaveDword(L"CaptureFps", s.capture.fpsMilli);
    SaveInputSettings(s.input);
    WriteRegString(L"NireEngine", s.nire.enginePath);
    SaveDword(L"NireOutputSize", s.nire.outputSize);
    SaveDword(L"NireTileMode", s.nire.tileMode);
    SaveDword(L"NireTileSize", s.nire.tileSize);
    SaveDword(L"NireTileOverlap", s.nire.tileOverlap);
    SaveDword(L"NireTemporal", s.nire.temporal);
    SaveDword(L"NireShowTimings", s.nire.showTimings);
    WriteRegString(L"RifeEngine", s.rife.enginePath);
    SaveDword(L"RifeBackend", s.rife.backend);
    SaveDword(L"RifeMultiplier", s.rife.multiplier);
    SaveDword(L"RifePacing", s.rife.pacing);
    SaveDword(L"RifeSceneFallback", s.rife.sceneChangeFallback);
    SaveDword(L"RifeProtectStatic", s.rife.protectStatic);
    SaveDword(L"RifeShowTimings", s.rife.showTimings);
    SaveDword(L"RifeSyncAudio", s.rife.syncAudio);
}

// Keeps Windows from parking this process on efficiency cores / low clocks,
// which shows up as uneven frame pacing on laptops.
void BoostProcess() {
    SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
    PROCESS_POWER_THROTTLING_STATE throttling{};
    throttling.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    throttling.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    throttling.StateMask = 0; // 0 = never throttle
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling,
                          &throttling, sizeof(throttling));
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
}

std::wstring PickFile(HWND owner, const wchar_t* filter, const std::wstring& initialDir = {}) {
    wchar_t path[MAX_PATH]{};
    OPENFILENAMEW dialog{};
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = owner;
    dialog.lpstrFilter = filter;
    dialog.lpstrFile = path;
    dialog.nMaxFile = MAX_PATH;
    if (!initialDir.empty()) dialog.lpstrInitialDir = initialDir.c_str();
    dialog.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    return GetOpenFileNameW(&dialog) ? std::wstring(path) : std::wstring();
}

// The folder of shipped models next to the exe ("models\\nire" or "models\\rife"),
// where the model picker starts. Empty when this build ships none.
std::wstring ShippedModelFolder(const wchar_t* kind) {
    wchar_t exe[MAX_PATH]{};
    const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return {};
    std::wstring dir(exe, n);
    dir = dir.substr(0, dir.find_last_of(L"\\/") + 1) + L"models\\" + kind;
    const DWORD attributes = GetFileAttributesW(dir.c_str());
    return attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY) ? dir : std::wstring();
}

class App {
public:
    App() : frameEvent_(CreateEventW(nullptr, FALSE, FALSE, nullptr)),
            capture_(frameEvent_) {
        if (!frameEvent_) throw std::runtime_error("CreateEvent failed.");
    }
    void SetStartupFile(std::wstring path) { startupFile_ = std::move(path); }

    ~App() {
        // Input first (sends a neutral pad), then Remote Play (releases all
        // buttons on the console and closes the session), then video/audio.
        input_.Stop();
        remote_.Stop();
        if (cursorHidden_) ClipCursor(nullptr);
        capture_.Stop();
        audio_.Stop();
        if (frameEvent_) CloseHandle(frameEvent_);
    }

    int Run(HINSTANCE instance) {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        BoostProcess();
        settings_ = LoadSettings();

        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.hInstance = instance;
        wc.lpszClassName = L"PS5DirectViewWindow";
        wc.lpfnWndProc = &App::WndProc;
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
        wc.hbrBackground = CreateSolidBrush(RGB(12, 14, 18));
        wc.style = CS_HREDRAW | CS_VREDRAW;
        if (!RegisterClassExW(&wc)) throw std::runtime_error("RegisterClassEx failed.");

        hwnd_ = CreateWindowExW(0, wc.lpszClassName, L"PS5 DirectView",
            WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 1300, 780,
            nullptr, nullptr, instance, this);
        if (!hwnd_) throw std::runtime_error("CreateWindowEx failed.");
        // Dark title bar and caption to match the UI (Windows 10 20H1+/11).
        const BOOL dark = TRUE;
        DwmSetWindowAttribute(hwnd_, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof(dark));
        const COLORREF caption = RGB(12, 14, 18);
        DwmSetWindowAttribute(hwnd_, 35 /* DWMWA_CAPTION_COLOR */, &caption, sizeof(caption));

        renderer_.Initialize(hwnd_);
        dvdiag::LogEnvironment(renderer_.Device());
        gpuMemory_.Init(renderer_.Device());
        LogSettings();
        capture_.SetDeviceManager(renderer_.DeviceManager());
        ui_.Initialize(renderer_.D2D());
        renderer_.SetOverlay([this](ID2D1DeviceContext* ctx, const D2D1_RECT_F& video) {
            ui_.Draw(ctx, video, settings_, BuildInfo());
            // WM_SETCURSOR only fires on mouse movement; once the UI fades out
            // while the mouse is idle, the pointer would otherwise linger over
            // the game. Re-apply the hide every frame.
            if (!ui_.ControlsVisible() || input_.Captured()) SetCursor(nullptr);
        });
        if (!settings_.overlayImage.empty() &&
            !ui_.LoadOverlayImage(renderer_.D2D(), settings_.overlayImage))
            settings_.overlayImage.clear();
        outputs_ = ListAudioOutputs();
        ApplyPicture();
        ApplyAudioLevels();
        audio_.SetOutput(settings_.audioOutput);
        rendererReady_ = true;

        // PS5 controller emulation: Remote Play worker + dedicated input thread.
        // Neither touches the capture or render threads.
        remote_.Start(hwnd_);
        remote_.SetAutoReconnect(settings_.input.autoReconnect);
        input_.SetSettings(settings_.input);
        input_.Start(hwnd_, [this](const PadState& pad) { remote_.SubmitPad(pad); });
        rpStatus_ = remote_.Status();
        if (settings_.input.connectOnStartup && rpStatus_.paired) remote_.Connect();

        SetTimer(hwnd_, kStatusTimer, 1000, nullptr);
        ShowWindow(hwnd_, SW_SHOWNORMAL);
        ApplyAlwaysOnTop();
        // Reopen fullscreen if it was left that way: fullscreen lets Windows
        // flip our frames straight to the display, skipping DWM composition.
        if (LoadDword(L"Fullscreen", 0)) ToggleFullscreen();
        if (!startupFile_.empty()) StartTestFile(startupFile_);
        else RefreshDevices();
        renderer_.Redraw();

        LOG_INFO("app", "Startup complete, entering the frame loop. F9 opens the log folder, Ctrl+F9 toggles verbose logging.");
        MSG message{};
        bool quit = false;
        while (!quit) {
            dvcrash::Heartbeat();
            // Experimental frame generation may ask for timed presents (its
            // waitable timer) and runs inference on a worker thread (its
            // work-done event); both join the capture event. Null = classic loop.
            const HANDLE pacing = renderer_.PacingTimer();
            const HANDLE work = renderer_.FrameGenWorkEvent();
            HANDLE handles[3] = {frameEvent_};
            DWORD count = 1;
            DWORD pacingIndex = 0, workIndex = 0; // 0 = not in the list
            if (pacing) { pacingIndex = count; handles[count++] = pacing; }
            if (work) { workIndex = count; handles[count++] = work; }
            const DWORD wait = MsgWaitForMultipleObjectsEx(
                count, handles, INFINITE, QS_ALLINPUT, MWMO_INPUTAVAILABLE);
            if (wait == WAIT_OBJECT_0) {
                OnFrameReady();
            } else if (pacingIndex && wait == WAIT_OBJECT_0 + pacingIndex) {
                renderer_.OnPacingTimer();
            } else if (workIndex && wait == WAIT_OBJECT_0 + workIndex) {
                renderer_.OnFrameGenWorkDone();
            } else if (wait == WAIT_OBJECT_0 + count) {
                while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
                    if (message.message == WM_QUIT) { quit = true; break; }
                    TranslateMessage(&message);
                    DispatchMessageW(&message);
                }
            } else {
                LOG_ERROR("app", "MsgWaitForMultipleObjectsEx returned %lu (GetLastError %lu)", wait, GetLastError());
                throw std::runtime_error("Window message wait failed.");
            }
        }
        return static_cast<int>(message.wParam);
    }

private:
    // ------------------------------------------------------------ devices

    void RefreshDevices() {
        std::wstring previous =
            selectedDevice_ >= 0 && selectedDevice_ < static_cast<int>(devices_.size())
                ? devices_[static_cast<size_t>(selectedDevice_)].symbolicLink : L"";
        if (previous.empty()) previous = ReadRegString(L"LastDevice");
        capture_.Stop();
        renderer_.ResetVideo();
        frame_ = {};
        lastFrameTick_ = 0;
        devices_ = EnumerateVideoDevices();
        selectedDevice_ = -1;
        if (devices_.size() != lastDeviceCount_) {
            LOG_INFO("capture", "Video devices found: %zu", devices_.size());
            for (const auto& d : devices_)
                LOG_INFO("capture", "  \"%s\" score %d  %s", dvlog::Utf8(d.name).c_str(), CaptureDeviceScore(d),
                         dvlog::Utf8(d.symbolicLink).c_str());
            lastDeviceCount_ = devices_.size();
        }
        if (devices_.empty()) {
            audio_.Stop();
            Redraw();
            return;
        }
        // Last-used device first, otherwise the best-looking USB capture card.
        int choice = 0;
        int best = std::numeric_limits<int>::min();
        for (size_t i = 0; i < devices_.size(); ++i) {
            int score = CaptureDeviceScore(devices_[i]);
            if (!previous.empty() && devices_[i].symbolicLink == previous) score += 10'000;
            if (score > best) { best = score; choice = static_cast<int>(i); }
        }
        ChooseDevice(choice, false);
    }

    // Retries the capture card after unplug, sleep, or a PS5 power cycle.
    void TryReconnect() {
        if (!testFile_.empty() || capture_.Running()) return;
        const ULONGLONG now = GetTickCount64();
        if (now - lastReconnectTick_ < 3000) return;
        lastReconnectTick_ = now;
        RefreshDevices();
    }

    void ResetStats() {
        firstFrameLogged_ = false;
        lastReceiveTime_ = 0;
        intervalMaxGapMs_ = intervalMaxAppMs_ = 0.0;
        intervalLateFrames_ = 0;
        statsDroppedBase_ = 0;
        lastFrameTick_ = 0;
        fpsLastTick_ = GetTickCount64();
        fpsLastCount_ = 0;
        measuredInputFps_ = 0.0;
        lastSequence_ = 0;
        droppedFrames_ = 0;
    }

    void ChooseDevice(int index, bool remember = true) {
        if (index < 0 || index >= static_cast<int>(devices_.size())) return;
        capture_.Stop();
        renderer_.ResetVideo();
        frame_ = {};
        ResetStats();
        selectedDevice_ = index;
        testFile_.clear();
        const std::wstring& link = devices_[static_cast<size_t>(index)].symbolicLink;
        // Explicit picks become the new default for next launch.
        if (remember) WriteRegString(L"LastDevice", link);
        LOG_INFO("capture", "Opening \"%s\"%s", dvlog::Utf8(devices_[static_cast<size_t>(index)].name).c_str(),
                 remember ? " (picked by user)" : " (auto-selected)");
        capture_.Start(link, settings_.capture);
        // Card HDMI audio follows the selected video device.
        if (settings_.audioEnabled) audio_.Start(link);
        else audio_.Stop();
        Redraw();
    }

    // A capture mode picked in Settings: restart the same card in that mode.
    // Only the video restarts; the card's HDMI audio keeps playing. The
    // renderer and the NIRE/RIFE stages start over, so the 30 fps detection
    // and RIFE's frame-rate measurement begin again from the new mode.
    void ApplyCaptureMode() {
        settings_.capture = capmode::Sanitize(settings_.capture);
        LOG_INFO("capture", "Capture mode set in Settings: %s", capmode::Describe(settings_.capture).c_str());
        if (!testFile_.empty()) return; // used the next time the capture card is opened
        if (selectedDevice_ < 0 || selectedDevice_ >= static_cast<int>(devices_.size())) return;
        capture_.Stop();
        renderer_.ResetVideo();
        frame_ = {};
        ResetStats();
        capture_.Start(devices_[static_cast<size_t>(selectedDevice_)].symbolicLink, settings_.capture);
        Redraw();
    }

    void StartTestFile(const std::wstring& path) {
        capture_.Stop();
        renderer_.ResetVideo();
        frame_ = {};
        ResetStats();
        testFile_ = path;
        audio_.Stop();
        LOG_INFO("capture", "Opening test video %s", dvlog::Utf8(path).c_str());
        capture_.Start(L"FILE:" + testFile_);
        Redraw();
    }

    // ------------------------------------------------------------ settings

    void ApplyPicture() {
        LOG_VERBOSE("app", "Picture: sharpen %d, range %d, vsync %d, FSR %d, 30-in-60 %d",
                    settings_.sharpLevel, settings_.rangeMode, settings_.vsync ? 1 : 0,
                    settings_.fsrUpscaling ? 1 : 0, settings_.frameGeneration ? 1 : 0);
        renderer_.SetFsrUpscaling(settings_.fsrUpscaling);
        renderer_.SetFrameGeneration(settings_.frameGeneration && !settings_.rife.enabled);
        renderer_.SetSharpness(kSharpLevels[settings_.sharpLevel]);
        renderer_.SetRangeOverride(settings_.rangeMode);
        renderer_.SetVSync(settings_.vsync);
    }

    // Creates, reconfigures or destroys the experimental stages to match the
    // Experimental tab. A stage that can't start switches its toggle back off
    // and leaves the reason on screen; nothing falls back silently.
    void ApplyExperimental() {
        settings_.nire.Clamp();
        settings_.rife.Clamp();
        LOG_INFO("exp", "Experimental settings: NIRE %s (model \"%s\", output size %d, tiles mode %d size %d overlap %d, "
                 "temporal %d) | RIFE %s (model \"%s\", backend %d, x%d, pacing %d, scene fallback %d, protect still %d, "
                 "audio sync %d)",
                 settings_.nire.enabled ? "ON" : "off", dvlog::Utf8(settings_.nire.enginePath).c_str(),
                 settings_.nire.outputSize, settings_.nire.tileMode, settings_.nire.tileSize, settings_.nire.tileOverlap,
                 settings_.nire.temporal ? 1 : 0, settings_.rife.enabled ? "ON" : "off",
                 dvlog::Utf8(settings_.rife.enginePath).c_str(), settings_.rife.backend, settings_.rife.multiplier,
                 settings_.rife.pacing, settings_.rife.sceneChangeFallback ? 1 : 0, settings_.rife.protectStatic ? 1 : 0,
                 settings_.rife.syncAudio ? 1 : 0);
        SyncNire(false);
        SyncRife(false);
        ApplyPicture();
        UpdateAudioSync();
    }

    // restart: create the stage again even when Configure() would keep it.
    void SyncNire(bool restart) {
        SyncStage("nire", settings_.nire, nireStage_, nireError_, restart,
                  [this](const NireSettings& s, std::wstring& error) {
                      return CreateNireStage(renderer_.Device(), s, error);
                  },
                  [this](std::unique_ptr<IUpscaleStage> stage) { renderer_.SetUpscaleStage(std::move(stage)); });
    }
    void SyncRife(bool restart) {
        SyncStage("rife", settings_.rife, rifeStage_, rifeError_, restart,
                  [this](const RifeSettings& s, std::wstring& error) {
                      return CreateRifeStage(renderer_.Device(), s, error);
                  },
                  [this](std::unique_ptr<IFrameGenStage> stage) { renderer_.SetFrameGenStage(std::move(stage)); });
    }

    // The default NIRE and RIFE models are picked for the frame size
    // (models/manifest.json), once, on a stage's first frame. When the
    // capture size changes (a new capture mode, the PS5 switching resolution,
    // another card) a stage on its default model starts again, so the model
    // for the new size is used. A model file the user chose stays: the stage
    // builds an engine for the new size by itself (once; engines are cached).
    void OnCaptureSizeChanged(unsigned width, unsigned height) {
        LOG_INFO("video", "Capture size changed: %ux%u -> %ux%u", frameWidth_, frameHeight_, width, height);
        const bool nire = nireStage_ && settings_.nire.enginePath.empty();
        const bool rife = rifeStage_ && settings_.rife.enginePath.empty();
        if (!nire && !rife) return;
        LOG_INFO("exp", "Restarting %s%s%s to pick the default model for %ux%u", nire ? "NIRE" : "",
                 nire && rife ? " and " : "", rife ? "RIFE" : "", width, height);
        if (nire) SyncNire(true);
        if (rife) SyncRife(true);
        UpdateAudioSync();
    }

    // "Delay audio to match" (RIFE card): holds the audio passthrough back as
    // long as RIFE holds real frames back. Called once a second and whenever
    // the Experimental settings change; switching off applies at once.
    void UpdateAudioSync() {
        double ms = 0.0;
        if (settings_.rife.syncAudio && rifeStage_)
            ms = audioSync_.Update(static_cast<double>(GetTickCount64()), rifeStage_->VideoDelayMs());
        else
            audioSync_.Reset();
        if (ms != audio_.VideoSyncDelayMs())
            LOG_INFO("audio", "Frame-generation sync: audio delayed by %.1f ms", ms);
        audio_.SetVideoSyncDelayMs(ms);
    }

    static StageStatus IdleStatus(bool available, const std::wstring& error) {
        StageStatus st;
        st.available = available;
        st.state = !available ? StageState::Unavailable :
                   error.empty() ? StageState::Off : StageState::Error;
        st.detail = !error.empty() ? error :
            available ? std::wstring(L"Ready. Switch it on to use the default model for this GPU, or choose a model file first.")
                      : std::wstring(L"Not built into this version of DirectView yet.");
        return st;
    }

    // Brings one experimental stage in line with its settings: removes it when
    // switched off, reconfigures it in place when it can, and otherwise
    // recreates it. A stage that can't start switches its toggle back off.
    template <typename StageT, typename SettingsT, typename CreateFn, typename InstallFn>
    static void SyncStage(const char* tag, SettingsT& settings, StageT*& stage, std::wstring& lastError,
                          bool restart, CreateFn create, InstallFn install) {
        if (!settings.enabled) {
            if (stage) { install(nullptr); stage = nullptr; }
            return;
        }
        if (stage && !restart && stage->Configure(settings)) return;
        install(nullptr);
        stage = nullptr;
        std::wstring error;
        const ULONGLONG started = GetTickCount64();
        auto created = create(settings, error);
        lastError = error;
        if (!created) {
            LOG_ERROR(tag, "Could not start: %s", dvlog::Utf8(error).c_str());
            settings.enabled = false;
            return;
        }
        LOG_INFO(tag, "Stage created in %llu ms", GetTickCount64() - started);
        stage = created.get();
        install(std::move(created));
    }

    StageStatus NireStatus() const {
        return nireStage_ ? nireStage_->Status() : IdleStatus(NireBackendAvailable(), nireError_);
    }
    StageStatus RifeStatus() const {
        return rifeStage_ ? rifeStage_->Status() : IdleStatus(RifeBackendAvailable(), rifeError_);
    }

    void ApplyAudioLevels() {
        audio_.SetVolume(settings_.volume / 100.0f);
        audio_.SetMuted(settings_.muted);
    }

    void ApplyAlwaysOnTop() {
        SetWindowPos(hwnd_, settings_.alwaysOnTop ? HWND_TOPMOST : HWND_NOTOPMOST,
                     0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
    }

    void RestartAudio() {
        if (settings_.audioEnabled && testFile_.empty() && selectedDevice_ >= 0 &&
            selectedDevice_ < static_cast<int>(devices_.size()))
            audio_.Start(devices_[static_cast<size_t>(selectedDevice_)].symbolicLink);
        else
            audio_.Stop();
    }

    void HandleUiEvents() {
        for (const UiEvent& e : ui_.TakeEvents()) {
            LOG_VERBOSE("ui", "Command %d (index %d)", static_cast<int>(e.command), e.index);
            switch (e.command) {
                case UiCommand::SelectDevice: ChooseDevice(e.index); break;
                case UiCommand::RefreshDevices: RefreshDevices(); break;
                case UiCommand::OpenTestVideo: {
                    const auto path = PickFile(hwnd_, kVideoFileFilter);
                    if (!path.empty()) StartTestFile(path);
                    break;
                }
                case UiCommand::ToggleFullscreen: ToggleFullscreen(); break;
                case UiCommand::PictureChanged: ApplyPicture(); break;
                case UiCommand::AudioToggled: RestartAudio(); break;
                case UiCommand::AudioOutputChanged: audio_.SetOutput(settings_.audioOutput); break;
                case UiCommand::VolumeChanged: ApplyAudioLevels(); break;
                case UiCommand::ChooseOverlayImage: {
                    const auto path = PickFile(hwnd_,
                        L"Images (*.png;*.jpg;*.jpeg;*.bmp)\0*.png;*.jpg;*.jpeg;*.bmp\0");
                    if (!path.empty() && ui_.LoadOverlayImage(renderer_.D2D(), path))
                        settings_.overlayImage = path;
                    break;
                }
                case UiCommand::ClearOverlayImage:
                    settings_.overlayImage.clear();
                    ui_.ClearOverlayImage();
                    break;
                case UiCommand::AlwaysOnTopChanged: ApplyAlwaysOnTop(); break;
                case UiCommand::OverlaysChanged: break;
                case UiCommand::RpConnect: remote_.Connect(); break;
                case UiCommand::RpDisconnect: remote_.Disconnect(); break;
                case UiCommand::RpDiscover: remote_.Discover(); break;
                case UiCommand::RpForget: remote_.Forget(); break;
                case UiCommand::RpPair:
                    remote_.Pair(ui_.Pair().host, ui_.Pair().account, ui_.Pair().pin);
                    ui_.ClearPin(); // single-use code: don't keep it around
                    break;
                case UiCommand::InputChanged:
                    settings_.input.Clamp();
                    input_.SetSettings(settings_.input);
                    remote_.SetAutoReconnect(settings_.input.autoReconnect);
                    if (!settings_.input.enabled) EndInputCapture();
                    break;
                case UiCommand::CaptureInput:
                    if (input_.Captured()) EndInputCapture(); else BeginInputCapture();
                    break;
                case UiCommand::CaptureModeChanged: ApplyCaptureMode(); break;
                case UiCommand::ExperimentalChanged: ApplyExperimental(); break;
                case UiCommand::ChooseEngineFile: {
                    const auto path = PickFile(hwnd_,
                        L"Engines and models (*.engine;*.plan;*.trt;*.onnx)\0*.engine;*.plan;*.trt;*.onnx\0All files\0*.*\0",
                        ShippedModelFolder(e.index == 0 ? L"nire" : L"rife"));
                    if (path.empty()) break;
                    (e.index == 0 ? settings_.nire.enginePath : settings_.rife.enginePath) = path;
                    ApplyExperimental();
                    break;
                }
                case UiCommand::ClearEngineFile:
                    (e.index == 0 ? settings_.nire.enginePath : settings_.rife.enginePath).clear();
                    ApplyExperimental();
                    break;
            }
            settingsDirty_ = true;
        }
    }

    // ------------------------------------------------------------ frames / UI

    UiInfo BuildInfo() {
        UiInfo info;
        info.hasVideo = renderer_.HasImage() && lastFrameTick_ != 0 &&
                        GetTickCount64() - lastFrameTick_ < 1500;
        info.capturing = capture_.Running();
        info.testFile = !testFile_.empty();
        info.fullscreen = fullscreen_;
        if (selectedDevice_ >= 0 && selectedDevice_ < static_cast<int>(devices_.size()))
            info.deviceName = devices_[static_cast<size_t>(selectedDevice_)].name;
        info.signal = capture_.Signal();
        if (devices_.empty() && testFile_.empty())
            info.message = L"Plug in your USB capture card. It connects automatically.";
        else if (capture_.Running()) {
            info.message = L"Check the HDMI cable and that the PS5 is on.\n"
                           L"PS5: Settings \x203A System \x203A HDMI \x203A Enable HDCP: Off";
            // A chosen mode the card lists but can't really deliver looks the same as no signal.
            if (!info.hasVideo && testFile_.empty() && !settings_.capture.IsAuto())
                info.message += L"\nCapture mode is " + dvlog::Wide(capmode::Describe(settings_.capture)) +
                                L": try Auto in Settings (Tab).";
        } else
            info.message = capture_.Status() + L"\nReconnecting automatically...";
        info.fps = measuredInputFps_;
        info.usbMs = pipelineLatencyMs_;
        info.appMs = appLatencyMs_;
        info.dropped = droppedFrames_;
        info.audioStatus = audio_.Status();
        info.audioPeak = audio_.Peak();
        for (const auto& d : devices_) info.devices.push_back(d.name);
        info.selectedDevice = selectedDevice_;
        info.outputs = outputs_;
        info.rp = rpStatus_;
        info.inputStats = inputStats_;
        info.pad = input_.CurrentPad();
        info.inputCaptured = input_.Captured();
        info.latencyHistory.assign(latencyHistory_.begin(), latencyHistory_.end());
        info.fpsHistory.assign(fpsHistory_.begin(), fpsHistory_.end());
        info.videoWidth = frameWidth_;
        info.videoHeight = frameHeight_;
        info.captureActive = capture_.ActiveMode();
        info.captureModeNote = capture_.ModeNote();
        if (ui_.SettingsOpen()) info.captureModes = capture_.Modes(); // only the picker needs them
        info.nire = NireStatus();
        info.rife = RifeStatus();
        info.builtinInterpolation = renderer_.BuiltinInterpolationStatus();
        info.rifeOrtBackend = RifeOrtBackendAvailable();
        info.audioSyncMs = audio_.VideoSyncDelayMs();
        return info;
    }

    bool VideoFlowing() const {
        return lastFrameTick_ != 0 && GetTickCount64() - lastFrameTick_ < 100;
    }

    // UI changes are drawn with the next video frame (<= 16 ms away); only
    // when no video is arriving do we present on our own.
    void Redraw() {
        if (rendererReady_ && !VideoFlowing()) renderer_.Redraw();
    }

    void OnFrameReady() {
        if (capture_.TryConsume(frame_)) {
            lastFrameTick_ = GetTickCount64();
            if (frameWidth_ && (frame_.format.width != frameWidth_ || frame_.format.height != frameHeight_))
                OnCaptureSizeChanged(frame_.format.width, frame_.format.height); // before the stages see the frame
            frameWidth_ = frame_.format.width;
            frameHeight_ = frame_.format.height;
            renderer_.Render(frame_);
            // Two separately measured legs, same QPC clock:
            //   USB:  driver frame timestamp -> app receives decoded frame
            //   App:  app receives frame -> Present() returned
            const LONGLONG presented = MFGetSystemTime();
            const double appMs = static_cast<double>(presented - frame_.receiveTime) / 10'000.0;
            if (frame_.receiveTime > 0 && appMs >= 0.0 && appMs < 500.0) { appSumMs_ += appMs; ++appSamples_; }
            if (frame_.sampleTime > 0 && frame_.receiveTime > 0) {
                const double usbMs = static_cast<double>(frame_.receiveTime - frame_.sampleTime) / 10'000.0;
                if (usbMs >= 0.0 && usbMs < 500.0) { latencySumMs_ += usbMs; ++latencySamples_; }
            }
            // Per-interval worst cases for the periodic stats line: app time,
            // gap between frames arriving, and frames arriving late (> 1.5x
            // the nominal frame time).
            if (frame_.receiveTime > 0) {
                if (appMs > intervalMaxAppMs_) intervalMaxAppMs_ = appMs;
                if (lastReceiveTime_ > 0) {
                    const double gapMs = static_cast<double>(frame_.receiveTime - lastReceiveTime_) / 10'000.0;
                    if (gapMs > intervalMaxGapMs_) intervalMaxGapMs_ = gapMs;
                    const double nominal = frame_.format.fps > 1.0 ? 1000.0 / frame_.format.fps : 0.0;
                    if (nominal > 0.0 && gapMs > nominal * 1.5) ++intervalLateFrames_;
                    if (gapMs > 250.0) LOG_WARN("capture", "Video stalled for %.0f ms before frame %llu", gapMs,
                                                static_cast<unsigned long long>(frame_.sequence));
                }
                lastReceiveTime_ = frame_.receiveTime;
            }
            if (!firstFrameLogged_) {
                firstFrameLogged_ = true;
                LOG_INFO("video", "First frame on screen: %ux%u @ %.3f fps nominal, sequence %llu",
                         frame_.format.width, frame_.format.height, frame_.format.fps,
                         static_cast<unsigned long long>(frame_.sequence));
            }
            // Frames the capture thread replaced before the UI drew them.
            if (lastSequence_ && frame_.sequence > lastSequence_ + 1)
                droppedFrames_ += frame_.sequence - lastSequence_ - 1;
            lastSequence_ = frame_.sequence;
            // Hand the capture buffer/decoder surface back immediately.
            frame_.buffer.Reset();
            frame_.sample.Reset();
        } else {
            Redraw(); // status change while waiting for a signal
        }
    }

    void OnTimer() {
        const ULONGLONG now = GetTickCount64();
        const std::uint64_t frames = capture_.FramesReceived();
        if (fpsLastTick_ > 0 && now > fpsLastTick_) {
            const auto newFrames = frames >= fpsLastCount_ ? frames - fpsLastCount_ : 0;
            measuredInputFps_ = static_cast<double>(newFrames) * 1000.0 /
                                static_cast<double>(now - fpsLastTick_);
        }
        fpsLastTick_ = now;
        fpsLastCount_ = frames;
        pipelineLatencyMs_ = latencySamples_ ? latencySumMs_ / latencySamples_ : 0.0;
        appLatencyMs_ = appSamples_ ? appSumMs_ / appSamples_ : 0.0;
        latencySumMs_ = appSumMs_ = 0.0;
        latencySamples_ = appSamples_ = 0;
        // One sample a second for the overlay sparklines.
        if (VideoFlowing()) {
            latencyHistory_.push_back(static_cast<float>(pipelineLatencyMs_ + appLatencyMs_));
            fpsHistory_.push_back(static_cast<float>(measuredInputFps_));
            while (latencyHistory_.size() > 60) latencyHistory_.pop_front();
            while (fpsHistory_.size() > 60) fpsHistory_.pop_front();
        }
        if (ui_.SettingsOpen() && ++outputRefresh_ % 3 == 0) outputs_ = ListAudioOutputs();
        if (settingsDirty_) { SaveSettings(settings_); settingsDirty_ = false; }
        UpdateAudioSync();
        rpStatus_ = remote_.Status();
        inputStats_ = input_.Stats();
        wchar_t title[160];
        if (appLatencyMs_ > 0)
            swprintf_s(title, L"PS5 DirectView  \x2014  %.0f fps  \x00B7  USB %.1f ms + app %.2f ms",
                       measuredInputFps_, pipelineLatencyMs_, appLatencyMs_);
        else
            wcscpy_s(title, L"PS5 DirectView");
        std::wstring displayTitle = title;
        if (settings_.fsrUpscaling) displayTitle += L" | FSR 1 EASU";
        if (settings_.frameGeneration) displayTitle += L" | 30-in-60 interpolation (requested)";
        if (nireStage_) displayTitle += L" | NIRE";
        if (rifeStage_) displayTitle += L" | RIFE";
        SetWindowTextW(hwnd_, displayTitle.c_str());
        LogTick();
        TryReconnect();
        Redraw();
    }

    // ------------------------------------------------------------ diagnostics

    void LogSettings() {
        LOG_INFO("app", "Settings: capture mode %s, sharpen %d, range %d, vsync %d, FSR %d, audio %d (output \"%s\", "
                 "vol %d%s), HUD %d, clean view %d, always-on-top %d, input %s",
                 capmode::Describe(settings_.capture).c_str(), settings_.sharpLevel, settings_.rangeMode,
                 settings_.vsync ? 1 : 0, settings_.fsrUpscaling ? 1 : 0,
                 settings_.audioEnabled ? 1 : 0, dvlog::Utf8(settings_.audioOutput).c_str(), settings_.volume,
                 settings_.muted ? ", muted" : "", settings_.hud ? 1 : 0, settings_.cleanView ? 1 : 0, settings_.alwaysOnTop ? 1 : 0,
                 settings_.input.enabled ? "enabled" : "off");
    }

    // Once a second: log anything that changed. Every 5 s (every second with
    // verbose logging) while video flows: one stats line.
    void LogTick() {
        const std::wstring status = capture_.Status();
        if (status != lastCaptureStatus_) {
            LOG_INFO("capture", "Status: %s", dvlog::Utf8(status).c_str());
            lastCaptureStatus_ = status;
        }
        const std::wstring signal = capture_.Signal();
        if (signal != lastSignal_) {
            LOG_INFO("capture", "Signal: %s", signal.empty() ? "(none)" : dvlog::Utf8(signal).c_str());
            lastSignal_ = signal;
        }
        const auto audio = audio_.Status();
        if (audio != lastAudioStatus_) {
            LOG_INFO("audio", "Status: %s", dvlog::Utf8(audio).c_str());
            lastAudioStatus_ = audio;
        }
        if (!rpLogged_ || rpStatus_.state != lastRpState_ || rpStatus_.message != lastRpMessage_) {
            const bool err = rpStatus_.error;
            DV_LOG(err ? dvlog::Level::Warn : dvlog::Level::Info, "ps5", "Remote Play: %s%s%s",
                   dvlog::Utf8(RpStateName(rpStatus_.state)).c_str(), rpStatus_.message.empty() ? "" : " | ",
                   dvlog::Utf8(rpStatus_.message).c_str());
            rpLogged_ = true;
            lastRpState_ = rpStatus_.state;
            lastRpMessage_ = rpStatus_.message;
        }
        const StageStatus nire = NireStatus();
        const StageStatus rife = RifeStatus();
        LogStageChange("nire", nire, nireLog_);
        LogStageChange("rife", rife, rifeLog_);

        double vramUsed = 0, vramBudget = 0;
        const bool haveVram = gpuMemory_.Query(vramUsed, vramBudget);
        const ULONGLONG now = GetTickCount64();
        if (haveVram && vramBudget > 0 && vramUsed > vramBudget * 0.9 && now - lastVramWarnTick_ > 60000) {
            lastVramWarnTick_ = now;
            LOG_WARN("gpu", "VRAM use %.0f MB is over 90%% of the %.0f MB budget Windows gives DirectView; "
                     "expect stutter or engine allocation failures", vramUsed, vramBudget);
        }

        const unsigned every = dvlog::Verbose() ? 1u : 5u;
        if (++statsTick_ % every != 0) return;
        const D3DRenderer::Timings t = renderer_.TakeTimings();
        if (!VideoFlowing() && !t.frames) return;
        const double n = t.frames ? static_cast<double>(t.frames) : 1.0;
        const double np = t.presents ? static_cast<double>(t.presents) : 1.0;
        const std::uint64_t droppedNow = droppedFrames_ - statsDroppedBase_;
        statsDroppedBase_ = droppedFrames_;
        char nireText[160] = "", rifeText[160] = "";
        const auto stageStats = [](char (&out)[160], const char* name, const StageStatus& st) {
            std::snprintf(out, sizeof(out), " | %s %s %.2f/%.2f/%.2f ms proc %llu drop %llu %.0f MB", name,
                          StageStateName(st.state), st.medianMs, st.p95Ms, st.p99Ms,
                          static_cast<unsigned long long>(st.processed),
                          static_cast<unsigned long long>(st.dropped), st.vramMB);
        };
        if (nireStage_) stageStats(nireText, "NIRE", nire);
        if (rifeStage_) stageStats(rifeText, "RIFE", rife);
        LOG_INFO("stats", "in %.1f fps %ux%u | usb %.1f ms app %.2f ms (max %.1f) | gap max %.1f ms, late %u | "
                 "dropped +%llu (%llu total) | render avg: convert %.2f upscale %.2f fg %.2f present %.2f "
                 "(max %.1f) total %.2f (max %.1f) ms, %llu frames %llu presents, %s | VRAM %.0f/%.0f MB | RAM %.0f MB%s%s",
                 measuredInputFps_, frameWidth_, frameHeight_, pipelineLatencyMs_, appLatencyMs_, intervalMaxAppMs_,
                 intervalMaxGapMs_, intervalLateFrames_,
                 static_cast<unsigned long long>(droppedNow), static_cast<unsigned long long>(droppedFrames_),
                 t.convertMs / n, t.upscaleMs / n, t.frameGenMs / n, t.presentMs / np, t.maxPresentMs,
                 t.totalMs / n, t.maxTotalMs, static_cast<unsigned long long>(t.frames),
                 static_cast<unsigned long long>(t.presents),
                 t.gpuCopies >= t.uploads ? "GPU frames" : "CPU uploads",
                 vramUsed, vramBudget, dvdiag::ProcessWorkingSetMB(), nireText, rifeText);
        intervalMaxAppMs_ = intervalMaxGapMs_ = 0.0;
        intervalLateFrames_ = 0;
    }

    void OpenLogFolder() {
        const std::wstring dir = dvlog::LogDirectory();
        if (dir.empty()) return;
        dvlog::Flush();
        const std::wstring log = dvlog::CurrentLogPath();
        const std::wstring args = L"/select,\"" + log + L"\"";
        ShellExecuteW(hwnd_, L"open", L"explorer.exe", args.c_str(), nullptr, SW_SHOWNORMAL);
    }

    // ------------------------------------------------------------ PS5 input capture

    // Pins the (hidden) cursor to one pixel in the middle of the window so mouse
    // movement can't reach the desktop or other monitors. Raw input still
    // delivers full relative motion to the input thread.
    void ClipToWindow() {
        RECT rc{};
        GetClientRect(hwnd_, &rc);
        MapWindowPoints(hwnd_, nullptr, reinterpret_cast<POINT*>(&rc), 2);
        const LONG cx = (rc.left + rc.right) / 2, cy = (rc.top + rc.bottom) / 2;
        const RECT clip{cx, cy, cx + 1, cy + 1};
        SetCursorPos(cx, cy);
        ClipCursor(&clip);
    }

    void BeginInputCapture() {
        if (!settings_.input.enabled) { ui_.OpenController(); Redraw(); return; }
        if (input_.Captured()) return;
        if (GetForegroundWindow() != hwnd_) SetForegroundWindow(hwnd_);
        ui_.CloseSettings();
        ReleaseCapture(); // the click that pressed "Capture" never gets its WM_LBUTTONUP
        ClipToWindow();
        if (!cursorHidden_) { ShowCursor(FALSE); cursorHidden_ = true; }
        input_.SetCaptured(true);
        Redraw();
    }

    // Safe to call repeatedly. The input thread sends the neutral pad.
    void EndInputCapture() {
        if (input_.Captured()) input_.SetCaptured(false);
        if (!cursorHidden_) return; // nothing of ours to undo (never touch other apps' clips)
        ClipCursor(nullptr);
        ShowCursor(TRUE);
        cursorHidden_ = false;
        ui_.Activity();
        Redraw();
    }

    // Normalises WM_KEYDOWN to the left/right-specific codes bindings use.
    static InputCode KeyCode(WPARAM vk, LPARAM lparam) {
        const UINT scan = (static_cast<UINT>(lparam) >> 16) & 0xFF;
        const bool extended = (lparam & (1 << 24)) != 0;
        switch (vk) {
            case VK_SHIFT: return static_cast<InputCode>(MapVirtualKeyW(scan, MAPVK_VSC_TO_VK_EX));
            case VK_CONTROL: return extended ? VK_RCONTROL : VK_LCONTROL;
            case VK_MENU: return extended ? VK_RMENU : VK_LMENU;
            default: return static_cast<InputCode>(vk & 0xFF);
        }
    }

    // While a mapping slot is listening, the next key/button is bound to it.
    bool TryBind(InputCode code) {
        if (!ui_.Listening()) return false;
        if (code == VK_ESCAPE) ui_.CancelListening();
        else if (code != VK_F8 && code != 0) ui_.AssignBinding(settings_, code);
        HandleUiEvents();
        Redraw();
        return true;
    }

    void ToggleFullscreen() {
        if (!fullscreen_) {
            savedStyle_ = GetWindowLongPtrW(hwnd_, GWL_STYLE);
            savedPlacement_.length = sizeof(savedPlacement_);
            GetWindowPlacement(hwnd_, &savedPlacement_);
            MONITORINFO info{};
            info.cbSize = sizeof(info);
            HMONITOR monitor = MonitorFromWindow(hwnd_, MONITOR_DEFAULTTONEAREST);
            if (!GetMonitorInfoW(monitor, &info)) return;
            SetWindowLongPtrW(hwnd_, GWL_STYLE, (savedStyle_ & ~WS_OVERLAPPEDWINDOW) | WS_POPUP);
            SetWindowPos(hwnd_, settings_.alwaysOnTop ? HWND_TOPMOST : HWND_TOP,
                         info.rcMonitor.left, info.rcMonitor.top,
                         info.rcMonitor.right - info.rcMonitor.left,
                         info.rcMonitor.bottom - info.rcMonitor.top,
                         SWP_FRAMECHANGED | SWP_NOOWNERZORDER);
            fullscreen_ = true;
        } else {
            SetWindowLongPtrW(hwnd_, GWL_STYLE, savedStyle_);
            SetWindowPlacement(hwnd_, &savedPlacement_);
            SetWindowPos(hwnd_, nullptr, 0, 0, 0, 0,
                         SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER |
                         SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
            fullscreen_ = false;
        }
        LOG_INFO("app", "Fullscreen %s", fullscreen_ ? "on" : "off");
        SaveDword(L"Fullscreen", fullscreen_ ? 1 : 0);
        Redraw();
    }

    void OnSize(unsigned width, unsigned height) {
        LOG_VERBOSE("app", "Window client size %ux%u", width, height);
        if (input_.Captured()) ClipToWindow();
        if (!rendererReady_ || !width || !height) return;
        renderer_.Resize(width, height);
        renderer_.Redraw();
    }

    float ToDip(int px) const { return px * 96.0f / renderer_.Dpi(); }

    void AfterInput(bool changed) {
        HandleUiEvents();
        if (changed) Redraw();
    }

    void ToggleCleanView() {
        ui_.Activity();
        settings_.cleanView = !settings_.cleanView;
        LOG_INFO("app", "Clean view (overlay hidden) %s", settings_.cleanView ? "ON" : "off");
        settingsDirty_ = true;
        Redraw();
    }

    bool OnKey(WPARAM key, LPARAM lparam) {
        const bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
        ui_.Activity();
        if (TryBind(KeyCode(key, lparam))) return true;
        if (key == VK_F8) { BeginInputCapture(); return true; }
        if (ui_.TextFocused()) {
            ui_.OnTextKey(key, ctrl);
            HandleUiEvents();
            Redraw();
            return true;
        }
        switch (key) {
            case 'O':
                if (!ctrl) return false;
                {
                    const auto path = PickFile(hwnd_, kVideoFileFilter);
                    if (!path.empty()) StartTestFile(path);
                }
                return true;
            case VK_F6:
                settings_.fsrUpscaling = !settings_.fsrUpscaling;
                renderer_.SetFsrUpscaling(settings_.fsrUpscaling);
                SetWindowTextW(hwnd_, settings_.fsrUpscaling
                    ? L"PS5 DirectView | FSR 1 EASU: on" : L"PS5 DirectView | FSR 1 EASU: off");
                settingsDirty_ = true;
                Redraw(); return true;
            case VK_F7:
                settings_.frameGeneration = !settings_.frameGeneration;
                if (settings_.frameGeneration && settings_.rife.enabled) {
                    settings_.rife.enabled = false; // one frame generator at a time
                    ApplyExperimental();
                }
                renderer_.SetFrameGeneration(settings_.frameGeneration);
                SetWindowTextW(hwnd_, renderer_.FrameGeneration()
                    ? L"PS5 DirectView | Motion interpolation: 30-in-60 (experimental)"
                    : L"PS5 DirectView | Motion interpolation: off");
                return true;
            case VK_F9:
                if (ctrl) {
                    const bool verbose = !dvlog::Verbose();
                    dvlog::SetVerbose(verbose);
                    SaveDword(L"LogVerbose", verbose ? 1 : 0);
                    LOG_INFO("app", "Verbose logging %s", verbose ? "ON" : "off");
                    SetWindowTextW(hwnd_, verbose ? L"PS5 DirectView | Verbose logging: on"
                                                  : L"PS5 DirectView | Verbose logging: off");
                } else {
                    OpenLogFolder();
                }
                return true;
            case VK_F11: ToggleFullscreen(); return true;
            case VK_ESCAPE:
                if (ui_.SettingsOpen()) ui_.ToggleSettings();
                else if (fullscreen_) ToggleFullscreen();
                break;
            case VK_TAB: ui_.ToggleSettings(); break;
            case 'P': ui_.OpenController(); break;
            case 'X': ui_.OpenExperimental(); break;
            case VK_F5: RefreshDevices(); return true;
            case 'M': settings_.muted = !settings_.muted; ApplyAudioLevels(); break;
            case 'H': settings_.hud = !settings_.hud; break;
            case 'C': settings_.crosshair = !settings_.crosshair; break;
            case 'S': settings_.sharpLevel = (settings_.sharpLevel + 1) % 4; ApplyPicture(); break;
            case 'R': settings_.rangeMode = (settings_.rangeMode + 1) % 3; ApplyPicture(); break;
            case 'V': settings_.vsync = !settings_.vsync; ApplyPicture(); break;
            case 'A': settings_.audioEnabled = !settings_.audioEnabled; RestartAudio(); break;
            default: return false;
        }
        settingsDirty_ = true;
        Redraw();
        return true;
    }

    LRESULT Handle(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam) {
        switch (message) {
            case WM_CREATE: return 0;
            case WM_SIZE:
                OnSize(LOWORD(lparam), HIWORD(lparam));
                return 0;
            case WM_ERASEBKGND:
                return 1; // the swap chain covers the whole client area
            case WM_DPICHANGED: {
                renderer_.SetDpi(static_cast<float>(HIWORD(wparam)));
                const RECT* r = reinterpret_cast<const RECT*>(lparam);
                SetWindowPos(hwnd, nullptr, r->left, r->top, r->right - r->left,
                             r->bottom - r->top, SWP_NOZORDER | SWP_NOACTIVATE);
                return 0;
            }
            case WM_MOUSEMOVE: {
                if (!trackingMouse_) {
                    TRACKMOUSEEVENT track{sizeof(track), TME_LEAVE, hwnd, 0};
                    trackingMouse_ = TrackMouseEvent(&track) != FALSE;
                }
                AfterInput(ui_.MouseMove(ToDip(GET_X_LPARAM(lparam)), ToDip(GET_Y_LPARAM(lparam))));
                return 0;
            }
            case WM_MOUSELEAVE:
                trackingMouse_ = false;
                ui_.MouseMove(-1, -1);
                Redraw();
                return 0;
            case WM_LBUTTONDOWN:
                if (TryBind(input_code::kMouseLeft)) return 0;
                SetCapture(hwnd);
                AfterInput(ui_.MouseDown(ToDip(GET_X_LPARAM(lparam)), ToDip(GET_Y_LPARAM(lparam))));
                return 0;
            case WM_LBUTTONUP:
                ReleaseCapture();
                if (ui_.MouseUp()) settingsDirty_ = true;
                AfterInput(true);
                return 0;
            case WM_RBUTTONDOWN:
                if (TryBind(input_code::kMouseRight)) return 0;
                if (ui_.RightDown(ToDip(GET_X_LPARAM(lparam)), ToDip(GET_Y_LPARAM(lparam)))) {
                    HandleUiEvents();
                    Redraw();
                }
                return 0;
            case WM_MBUTTONDOWN:
                TryBind(input_code::kMouseMiddle);
                return 0;
            case WM_XBUTTONDOWN:
                TryBind(GET_XBUTTON_WPARAM(wparam) == XBUTTON1 ? input_code::kMouseX1
                                                               : input_code::kMouseX2);
                return TRUE;
            case WM_LBUTTONDBLCLK:
                ToggleFullscreen();
                return 0;
            case WM_MOUSEWHEEL: {
                if (TryBind(GET_WHEEL_DELTA_WPARAM(wparam) > 0 ? input_code::kWheelUp
                                                               : input_code::kWheelDown))
                    return 0;
                POINT p{GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)};
                ScreenToClient(hwnd, &p);
                AfterInput(ui_.Wheel(ToDip(p.x), ToDip(p.y),
                                     static_cast<float>(GET_WHEEL_DELTA_WPARAM(wparam))));
                return 0;
            }
            case WM_KEYDOWN:
                if (OnKey(wparam, lparam)) return 0;
                break;
            case WM_CHAR:
                if (ui_.OnChar(static_cast<wchar_t>(wparam))) { Redraw(); return 0; }
                break;
            case WM_SYSKEYDOWN:
                if (TryBind(KeyCode(wparam, lparam))) return 0;
                // F10 arrives here (it is the menu key); eat it so the
                // window menu doesn't take focus.
                if (wparam == VK_F10 && !ui_.TextFocused()) { ToggleCleanView(); return 0; }
                if (wparam == VK_RETURN && (lparam & (1LL << 29))) {
                    ToggleFullscreen(); return 0;
                }
                break;
            case WM_TIMER:
                if (wparam == kStatusTimer) { OnTimer(); return 0; }
                break;
            case WM_DEVICECHANGE:
                // Capture card plugged in: connect without waiting for the timer.
                if (wparam == 0x0007 /* DBT_DEVNODES_CHANGED */) {
                    LOG_VERBOSE("app", "Device list changed (USB plug/unplug)");
                    lastReconnectTick_ = 0;
                    TryReconnect();
                    if (ui_.SettingsOpen()) outputs_ = ListAudioOutputs();
                }
                break;
            case WM_ACTIVATE:
                // Focus lost (Alt+Tab, another window, lock screen): release
                // the mouse and every held controller input immediately.
                if (LOWORD(wparam) == WA_INACTIVE) EndInputCapture();
                break;
            case WM_MOVE:
            case WM_DISPLAYCHANGE:
                if (input_.Captured()) ClipToWindow();
                break;
            case InputManager::kReleasedMessage: // F8/Esc or focus loss, from the input thread
                EndInputCapture();
                return 0;
            case RemotePlayClient::kStatusMessage:
                rpStatus_ = remote_.Status();
                Redraw();
                return 0;
            case WM_SETCURSOR:
                // No mouse pointer over the game once the controls fade out.
                if (LOWORD(lparam) == HTCLIENT && (!ui_.ControlsVisible() || input_.Captured())) {
                    SetCursor(nullptr);
                    return TRUE;
                }
                break;
            case WM_CLOSE:
                DestroyWindow(hwnd);
                return 0;
            case WM_POWERBROADCAST:
                if (wparam == PBT_APMSUSPEND) LOG_INFO("app", "PC is going to sleep");
                else if (wparam == PBT_APMRESUMEAUTOMATIC) LOG_INFO("app", "PC resumed from sleep");
                break;
            case WM_DESTROY:
                LOG_INFO("app", "Window closing");
                KillTimer(hwnd, kStatusTimer);
                EndInputCapture();
                SaveSettings(settings_);
                PostQuitMessage(0);
                return 0;
            default: break;
        }
        return DefWindowProcW(hwnd, message, wparam, lparam);
    }

    static LRESULT CALLBACK WndProc(HWND hwnd, UINT message,
                                     WPARAM wparam, LPARAM lparam) {
        App* app = reinterpret_cast<App*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        if (message == WM_NCCREATE) {
            const auto* create = reinterpret_cast<CREATESTRUCTW*>(lparam);
            app = static_cast<App*>(create->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(app));
        }
        if (!app) return DefWindowProcW(hwnd, message, wparam, lparam);
        dvcrash::Heartbeat(); // modal loops (menus, dialogs, window drag) still dispatch here
        try {
            return app->Handle(hwnd, message, wparam, lparam);
        } catch (const std::exception& e) {
            LOG_ERROR("app", "Fatal error handling window message 0x%04X: %s", message, e.what());
            const std::wstring wide = FatalErrorText(e.what());
            MessageBoxW(hwnd, wide.c_str(), L"PS5 DirectView error", MB_OK | MB_ICONERROR);
            DestroyWindow(hwnd);
            return 0;
        }
    }

    // Diagnostics (see LogTick).
    dvdiag::GpuMemoryProbe gpuMemory_;
    std::wstring lastCaptureStatus_, lastSignal_, lastAudioStatus_, lastRpMessage_;
    RpState lastRpState_ = RpState::NotPaired;
    bool rpLogged_ = false;
    StageLogState nireLog_, rifeLog_;
    unsigned statsTick_ = 0;
    std::uint64_t statsDroppedBase_ = 0;
    size_t lastDeviceCount_ = static_cast<size_t>(-1);
    ULONGLONG lastVramWarnTick_ = 0;
    LONGLONG lastReceiveTime_ = 0;
    double intervalMaxGapMs_ = 0.0, intervalMaxAppMs_ = 0.0;
    unsigned intervalLateFrames_ = 0;
    bool firstFrameLogged_ = false;

    HWND hwnd_ = nullptr;
    HANDLE frameEvent_;
    CaptureService capture_;
    D3DRenderer renderer_;
    AudioPassthrough audio_;
    Ui ui_;
    Settings settings_;
    bool settingsDirty_ = false;
    RemotePlayClient remote_;
    InputManager input_;
    RpStatus rpStatus_;
    InputStats inputStats_;
    bool cursorHidden_ = false;
    std::vector<AudioOutput> outputs_;
    unsigned outputRefresh_ = 0;
    VideoFrame frame_;
    std::vector<VideoDevice> devices_;
    int selectedDevice_ = -1;
    std::wstring testFile_;
    std::wstring startupFile_;
    ULONGLONG lastFrameTick_ = 0;
    ULONGLONG lastReconnectTick_ = 0;
    double latencySumMs_ = 0.0;
    std::uint64_t latencySamples_ = 0;
    double pipelineLatencyMs_ = 0.0;
    double appSumMs_ = 0.0;
    std::uint64_t appSamples_ = 0;
    double appLatencyMs_ = 0.0;
    std::uint64_t lastSequence_ = 0;
    std::uint64_t droppedFrames_ = 0;
    ULONGLONG fpsLastTick_ = 0;
    std::uint64_t fpsLastCount_ = 0;
    double measuredInputFps_ = 0.0;
    std::deque<float> latencyHistory_, fpsHistory_;
    unsigned frameWidth_ = 0, frameHeight_ = 0;
    // Experimental stages are owned by the renderer; these are borrowed views.
    INireStage* nireStage_ = nullptr;
    IRifeStage* rifeStage_ = nullptr;
    audiosync::AudioSyncFollower audioSync_; // RIFE real-frame hold -> audio delay
    std::wstring nireError_, rifeError_;
    bool rendererReady_ = false;
    bool fullscreen_ = false;
    bool trackingMouse_ = false;
    LONG_PTR savedStyle_ = 0;
    WINDOWPLACEMENT savedPlacement_{};
};
} // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int) {
    // Logging and crash reporting come first so even startup failures leave
    // a trace. "--verbose" (or Ctrl+F9 in the app, remembered) logs more.
    bool verbose = LoadDword(L"LogVerbose", 0) != 0;
    std::wstring startupFile;
    {
        int argc = 0;
        if (LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc)) {
            for (int i = 1; i < argc; ++i) {
                const std::wstring arg = argv[i];
                if (arg == L"--verbose") verbose = true;
                // "PS5DirectView.exe --file clip.mp4" opens a test video instead of USB.
                else if (arg == L"--file" && i + 1 < argc) startupFile = argv[++i];
            }
            LocalFree(argv);
        }
    }
    dvlog::Init(verbose);
    dvcrash::Install();
    dvcrash::MarkSessionStart();
    dvdiag::LogBuild(GetCommandLineW());

    const HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    if (FAILED(com)) {
        LOG_ERROR("app", "CoInitializeEx failed: %s", dvdiag::HResultText(com).c_str());
        dvlog::Shutdown();
        MessageBoxW(nullptr, L"Failed to initialize COM.", L"PS5 DirectView",
                    MB_OK | MB_ICONERROR);
        return 1;
    }
    const HRESULT mf = MFStartup(MF_VERSION);
    if (FAILED(mf)) {
        LOG_ERROR("app", "MFStartup failed: %s (Media Feature Pack missing on an N edition of Windows?)",
                  dvdiag::HResultText(mf).c_str());
        CoUninitialize();
        dvlog::Shutdown();
        MessageBoxW(nullptr, L"Failed to initialize Media Foundation.",
                    L"PS5 DirectView", MB_OK | MB_ICONERROR);
        return 1;
    }
    int code = 0;
    try {
        App app;
        if (!startupFile.empty()) app.SetStartupFile(startupFile);
        code = app.Run(instance);
    } catch (const std::exception& e) {
        LOG_ERROR("app", "Fatal error: %s", e.what());
        const std::wstring text = FatalErrorText(e.what());
        MessageBoxW(nullptr, text.c_str(), L"PS5 DirectView fatal error",
                    MB_OK | MB_ICONERROR);
        code = 1;
    }
    MFShutdown();
    CoUninitialize();
    LOG_INFO("app", "Exit code %d", code);
    dvcrash::MarkSessionCleanExit();
    dvlog::Shutdown();
    return code;
}
