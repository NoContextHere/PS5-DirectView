#pragma once

// DirectView diagnostic log.
//
// Cheap enough to leave on during play:
//  * A call below the active level costs one relaxed atomic load.
//  * A call that logs formats into a stack buffer and copies it into a fixed
//    in-memory ring (one short mutex hold, no heap, no disk I/O).
//  * A background thread writes the ring to disk about four times a second.
//    Errors wake it straight away so they reach the file even if the app dies
//    a moment later.
//
// The ring also keeps the most recent lines for the crash report, so a crash
// summary shows what happened just before, even lines not yet on disk.
//
// Files (Windows): %LOCALAPPDATA%\PS5DirectView\logs\DirectView-<date>_<time>.log
// Crash dumps:      %LOCALAPPDATA%\PS5DirectView\crashes\  (see CrashHandler.h)
// See docs/DIAGNOSTICS.md.

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#ifdef _MSC_VER
  #include <sal.h>
#endif

namespace dvlog {

enum class Level : int { Error = 0, Warn = 1, Info = 2, Verbose = 3 };

// Opens a new session log and starts the writer thread. Safe to call once;
// before Init (or if the log folder can't be created) lines still go to the
// in-memory ring and the debugger output.
void Init(bool verbose);
// Flushes everything, writes the "clean exit" line and closes the file.
void Shutdown();

bool Enabled(Level level) noexcept;
void SetVerbose(bool verbose) noexcept;
bool Verbose() noexcept;

// printf-style. `tag` is a short subsystem name ("capture", "nire", ...).
#if defined(__GNUC__) || defined(__clang__)
void Write(Level level, const char* tag, const char* format, ...) noexcept
    __attribute__((format(printf, 3, 4)));
#else
void Write(Level level, const char* tag, _Printf_format_string_ const char* format, ...) noexcept;
#endif
void WriteV(Level level, const char* tag, const char* format, va_list args) noexcept;

// Blocks until everything logged so far is on disk (at most ~1 s).
void Flush() noexcept;

// Copies up to `maxLines` of the most recent lines (oldest first) to `sink`.
// Used by the crash handler; never allocates and never blocks for long, so it
// is safe to call from a crashed process.
using Sink = void (*)(const char* text, std::size_t length, void* user);
void CopyRecent(std::size_t maxLines, Sink sink, void* user) noexcept;

// Crash-path variant of Write + Flush: never blocks longer than `timeoutMs`
// even if the crashed thread was holding the log lock. Returns true if the
// line reached the file.
bool WriteCrashNotice(const char* text, int timeoutMs) noexcept;

// Paths (empty before Init on platforms without a log folder).
using PathString = std::wstring;
PathString DataDirectory();   // %LOCALAPPDATA%\PS5DirectView
PathString LogDirectory();    // ...\logs
PathString CrashDirectory();  // ...\crashes
PathString CurrentLogPath();

// The one UTF-8 <-> UTF-16 conversion pair for the whole app. Invalid input
// never throws and never comes back empty: a bad byte sequence or a lone
// surrogate becomes U+FFFD, and if Windows can't convert at all, ASCII is
// kept and anything else becomes U+FFFD / '?'. The length is the string's own
// size, so embedded NULs are kept; a null pointer reads as "".
std::string Utf8(std::wstring_view text);
std::string Utf8(const wchar_t* text);
std::wstring Wide(std::string_view text);

} // namespace dvlog

// The macros skip argument evaluation entirely when the level is off.
#define DV_LOG(level, tag, ...) \
    do { if (::dvlog::Enabled(level)) ::dvlog::Write(level, tag, __VA_ARGS__); } while (0)
#define LOG_ERROR(tag, ...) DV_LOG(::dvlog::Level::Error, tag, __VA_ARGS__)
#define LOG_WARN(tag, ...) DV_LOG(::dvlog::Level::Warn, tag, __VA_ARGS__)
#define LOG_INFO(tag, ...) DV_LOG(::dvlog::Level::Info, tag, __VA_ARGS__)
#define LOG_VERBOSE(tag, ...) DV_LOG(::dvlog::Level::Verbose, tag, __VA_ARGS__)
