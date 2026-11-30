#include "Log.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>
#include <algorithm>

#ifdef _WIN32
  #include <windows.h>
  #include <shlobj.h>
#else
  #include <pthread.h>
  #include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace dvlog {
namespace {

constexpr std::size_t kSlotBytes = 496;   // one line, truncated if longer
constexpr std::size_t kSlots = 4096;      // ~2 MB ring, several minutes of Info
constexpr int kKeepLogs = 20;             // older session logs are deleted
constexpr std::uint64_t kMaxFileBytes = 256ull << 20; // stop Info/Verbose past this

struct Slot {
    std::uint32_t length = 0;
    char text[kSlotBytes];
};

struct State {
    std::atomic<int> level{static_cast<int>(Level::Info)};
    std::mutex mutex;              // guards ring head/tail and slots
    std::condition_variable wake;
    std::condition_variable flushed;
    Slot* slots = nullptr;         // kSlots, allocated once
    std::uint64_t head = 0;        // next line number to write into the ring
    std::uint64_t written = 0;     // lines already handed to the file
    std::uint64_t flushRequest = 0;
    std::uint64_t durable = 0;     // lines fflush()ed to disk
    std::atomic<std::uint64_t> lost{0};
    bool stop = false;
    bool urgent = false;
    std::FILE* file = nullptr;
    std::uint64_t fileBytes = 0;
    std::atomic<bool> fileCapped{false};
    std::thread writer;
    PathString dataDir, logDir, crashDir, logPath;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};

State& S() {
    // Never destroyed: other static destructors and the crash handler may
    // still log during shutdown.
    static State* state = [] {
        auto* s = new State();
        s->slots = new Slot[kSlots];
        return s;
    }();
    return *state;
}

const char kLevelChar[] = {'E', 'W', 'I', 'V'};

unsigned long ThreadId() {
#ifdef _WIN32
    return static_cast<unsigned long>(GetCurrentThreadId());
#else
    return static_cast<unsigned long>(reinterpret_cast<std::uintptr_t>(pthread_self()) & 0xFFFFFF);
#endif
}

std::size_t Prefix(char* out, std::size_t cap, Level level, const char* tag) {
    const double up = std::chrono::duration<double>(std::chrono::steady_clock::now() - S().start).count();
    int n = 0;
#ifdef _WIN32
    SYSTEMTIME t{};
    GetLocalTime(&t);
    n = std::snprintf(out, cap, "%02u:%02u:%02u.%03u +%9.3f %c %-8.8s [%5lu] ",
                      t.wHour, t.wMinute, t.wSecond, t.wMilliseconds, up,
                      kLevelChar[static_cast<int>(level)], tag ? tag : "", ThreadId());
#else
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    localtime_r(&tt, &tm);
    const int ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()).count() % 1000);
    n = std::snprintf(out, cap, "%02d:%02d:%02d.%03d +%9.3f %c %-8.8s [%5lu] ",
                      tm.tm_hour, tm.tm_min, tm.tm_sec, ms, up,
                      kLevelChar[static_cast<int>(level)], tag ? tag : "", ThreadId());
#endif
    return n < 0 ? 0 : std::min(static_cast<std::size_t>(n), cap - 1);
}

void WriteFileLocked(State& s, const char* data, std::size_t size) {
    if (!s.file || !size) return;
    std::fwrite(data, 1, size, s.file);
    s.fileBytes += size;
}

// Moves lines [written, head) from the ring to the file. Copies under the
// lock, writes outside it so loggers never wait on the disk.
void Drain(State& s, std::vector<char>& scratch) {
    std::uint64_t from = 0, to = 0, lostNow = 0;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        from = s.written;
        to = s.head;
        if (to - from > kSlots) {           // overrun: oldest lines were overwritten
            lostNow = to - from - kSlots;
            from = to - kSlots;
        }
        scratch.clear();
        for (std::uint64_t i = from; i < to; ++i) {
            const Slot& slot = s.slots[i % kSlots];
            scratch.insert(scratch.end(), slot.text, slot.text + slot.length);
        }
        s.written = to;
    }
    if (lostNow) {
        s.lost += lostNow;
        char note[96];
        const int n = std::snprintf(note, sizeof(note),
            "---- %llu log lines lost (writer fell behind) ----\n",
            static_cast<unsigned long long>(lostNow));
        if (n > 0) WriteFileLocked(s, note, static_cast<std::size_t>(n));
    }
    if (!scratch.empty()) WriteFileLocked(s, scratch.data(), scratch.size());
    if (s.file) std::fflush(s.file);
    if (!s.fileCapped && s.fileBytes > kMaxFileBytes) {
        s.fileCapped = true;
        const char note[] = "---- log file reached 256 MB; only warnings and errors from here ----\n";
        WriteFileLocked(s, note, sizeof(note) - 1);
        std::fflush(s.file);
    }
    std::lock_guard<std::mutex> lock(s.mutex);
    s.durable = to;
}

void WriterLoop() {
    State& s = S();
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    using DescribeFn = HRESULT(WINAPI*)(HANDLE, PCWSTR);
    if (const auto describe = reinterpret_cast<DescribeFn>(
            GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "SetThreadDescription")))
        describe(GetCurrentThread(), L"DirectView log writer");
#endif
    std::vector<char> scratch;
    scratch.reserve(kSlots * 128);
    for (;;) {
        bool stopping = false;
        {
            std::unique_lock<std::mutex> lock(s.mutex);
            s.wake.wait_for(lock, std::chrono::milliseconds(250),
                            [&] { return s.stop || s.urgent || s.flushRequest > s.durable; });
            s.urgent = false;
            stopping = s.stop;
        }
        Drain(s, scratch);
        s.flushed.notify_all();
        if (stopping) break;
    }
}

#ifdef _WIN32
std::wstring KnownLocalAppData() {
    PWSTR path = nullptr;
    std::wstring result;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &path)) && path)
        result = path;
    if (path) CoTaskMemFree(path);
    if (result.empty()) {
        wchar_t buffer[MAX_PATH]{};
        if (GetEnvironmentVariableW(L"LOCALAPPDATA", buffer, MAX_PATH)) result = buffer;
    }
    return result;
}
#endif

void PruneOldLogs(const fs::path& dir) {
    std::error_code ec;
    std::vector<fs::path> logs;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        const auto name = entry.path().filename().string();
        if (name.rfind("DirectView-", 0) == 0 && entry.path().extension() == ".log")
            logs.push_back(entry.path());
    }
    if (logs.size() < static_cast<std::size_t>(kKeepLogs)) return;
    std::sort(logs.begin(), logs.end()); // names sort by date/time
    for (std::size_t i = 0; i + kKeepLogs - 1 < logs.size(); ++i) fs::remove(logs[i], ec);
}

} // namespace

#ifdef _WIN32
std::string Utf8(const wchar_t* text) {
    if (!text || !*text) return {};
    const int len = static_cast<int>(wcslen(text));
    const int count = WideCharToMultiByte(CP_UTF8, 0, text, len, nullptr, 0, nullptr, nullptr);
    std::string out(static_cast<std::size_t>(count > 0 ? count : 0), '\0');
    if (count > 0) WideCharToMultiByte(CP_UTF8, 0, text, len, out.data(), count, nullptr, nullptr);
    return out;
}
std::string Utf8(const std::wstring& text) { return Utf8(text.c_str()); }
#endif

bool Enabled(Level level) noexcept {
    return static_cast<int>(level) <= S().level.load(std::memory_order_relaxed);
}

void SetVerbose(bool verbose) noexcept {
    S().level.store(static_cast<int>(verbose ? Level::Verbose : Level::Info), std::memory_order_relaxed);
}

bool Verbose() noexcept { return Enabled(Level::Verbose); }

void WriteV(Level level, const char* tag, const char* format, va_list args) noexcept {
    State& s = S();
    if (s.fileCapped && level > Level::Warn) return;
    char line[kSlotBytes];
    std::size_t n = Prefix(line, sizeof(line), level, tag);
    const int body = std::vsnprintf(line + n, sizeof(line) - n, format, args);
    if (body > 0) n = std::min(n + static_cast<std::size_t>(body), sizeof(line) - 2);
    // One line per entry: fold embedded newlines.
    for (std::size_t i = 0; i < n; ++i) if (line[i] == '\n' || line[i] == '\r') line[i] = ' ';
    line[n++] = '\n';
#ifdef _WIN32
    if (IsDebuggerPresent()) {
        line[n] = '\0';
        OutputDebugStringA(line);
    }
#endif
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        Slot& slot = s.slots[s.head % kSlots];
        std::memcpy(slot.text, line, n);
        slot.length = static_cast<std::uint32_t>(n);
        ++s.head;
        if (level <= Level::Warn) s.urgent = true;
    }
    if (level <= Level::Warn) s.wake.notify_one();
}

void Write(Level level, const char* tag, const char* format, ...) noexcept {
    va_list args;
    va_start(args, format);
    WriteV(level, tag, format, args);
    va_end(args);
}

void Flush() noexcept {
    State& s = S();
    if (!s.writer.joinable()) return;
    std::unique_lock<std::mutex> lock(s.mutex);
    const std::uint64_t target = s.head;
    s.flushRequest = target;
    s.wake.notify_one();
    s.flushed.wait_for(lock, std::chrono::seconds(1), [&] { return s.durable >= target; });
}

void CopyRecent(std::size_t maxLines, Sink sink, void* user) noexcept {
    State& s = S();
    // A crashed thread may own the mutex. Wait briefly, then read anyway:
    // a torn line in a crash report beats no report.
    bool locked = false;
    for (int i = 0; i < 50 && !locked; ++i) {
        locked = s.mutex.try_lock();
        if (!locked) std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }
    const std::uint64_t head = s.head;
    const std::uint64_t count = std::min<std::uint64_t>({head, kSlots, maxLines});
    for (std::uint64_t i = head - count; i < head; ++i) {
        const Slot& slot = s.slots[i % kSlots];
        if (slot.length && slot.length <= kSlotBytes) sink(slot.text, slot.length, user);
    }
    if (locked) s.mutex.unlock();
}

bool WriteCrashNotice(const char* text, int timeoutMs) noexcept {
    State& s = S();
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeoutMs);
    std::unique_lock<std::mutex> lock(s.mutex, std::defer_lock);
    while (!lock.try_lock()) {
        if (Clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    char line[kSlotBytes];
    std::size_t n = Prefix(line, sizeof(line), Level::Error, "crash");
    const int body = std::snprintf(line + n, sizeof(line) - n, "%s", text ? text : "");
    if (body > 0) n = std::min(n + static_cast<std::size_t>(body), sizeof(line) - 2);
    for (std::size_t i = 0; i < n; ++i) if (line[i] == '\n' || line[i] == '\r') line[i] = ' ';
    line[n++] = '\n';
    Slot& slot = s.slots[s.head % kSlots];
    std::memcpy(slot.text, line, n);
    slot.length = static_cast<std::uint32_t>(n);
    const std::uint64_t target = ++s.head;
    if (!s.writer.joinable()) return false;
    s.flushRequest = target;
    s.wake.notify_one();
    return s.flushed.wait_until(lock, deadline, [&] { return s.durable >= target; });
}

std::uint64_t LostLines() noexcept { return S().lost.load(); }

PathString DataDirectory() { return S().dataDir; }
PathString LogDirectory() { return S().logDir; }
PathString CrashDirectory() { return S().crashDir; }
PathString CurrentLogPath() { return S().logPath; }

void Init(bool verbose) {
    State& s = S();
    if (s.writer.joinable()) return;
    SetVerbose(verbose);
    std::error_code ec;
#ifdef _WIN32
    const std::wstring base = KnownLocalAppData();
    if (!base.empty()) {
        const fs::path data = fs::path(base) / L"PS5DirectView";
        s.dataDir = data.wstring();
        s.logDir = (data / L"logs").wstring();
        s.crashDir = (data / L"crashes").wstring();
    }
#else
    if (const char* home = std::getenv("HOME")) {
        const fs::path data = fs::path(home) / "Library" / "Logs" / "PS5DirectView";
        s.dataDir = data.string();
        s.logDir = (data / "logs").string();
        s.crashDir = (data / "crashes").string();
    }
#endif
    if (!s.logDir.empty()) {
        fs::create_directories(fs::path(s.logDir), ec);
        fs::create_directories(fs::path(s.crashDir), ec);
        PruneOldLogs(fs::path(s.logDir));
        char stamp[32];
        const std::time_t now = std::time(nullptr);
        std::tm tm{};
#ifdef _WIN32
        localtime_s(&tm, &now);
#else
        localtime_r(&now, &tm);
#endif
        std::strftime(stamp, sizeof(stamp), "%Y-%m-%d_%H-%M-%S", &tm);
        const fs::path path = fs::path(s.logDir) / (std::string("DirectView-") + stamp + ".log");
#ifdef _WIN32
        s.logPath = path.wstring();
        s.file = _wfopen(s.logPath.c_str(), L"wb");
#else
        s.logPath = path.string();
        s.file = std::fopen(s.logPath.c_str(), "wb");
#endif
        if (s.file) std::setvbuf(s.file, nullptr, _IOFBF, 1 << 16);
    }
    s.writer = std::thread(WriterLoop);
}

void Shutdown() {
    State& s = S();
    if (!s.writer.joinable()) return;
    LOG_INFO("app", "Clean exit. %llu log lines lost to overruns.",
             static_cast<unsigned long long>(s.lost.load()));
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.stop = true;
    }
    s.wake.notify_one();
    s.writer.join();
    if (s.file) { std::fclose(s.file); s.file = nullptr; }
}

} // namespace dvlog
