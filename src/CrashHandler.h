#pragma once

// Crash and hang reporting (Windows).
//
// Whatever takes the app down, DirectView tries to leave two files in
// %LOCALAPPDATA%\PS5DirectView\crashes\ before it goes:
//   crash-<date>_<time>.dmp  Windows minidump (open in Visual Studio / WinDbg
//                            next to PS5DirectView.pdb). The recent log lines
//                            are embedded in it as a comment stream too.
//   crash-<date>_<time>.txt  Plain-text summary: what failed, where (module +
//                            offset, symbol when the .pdb is next to the exe),
//                            the call stack, loaded modules and the last few
//                            hundred log lines.
// and then shows a message box saying where they are.
//
// Covered: access violations and other SEH exceptions on any thread, stack
// overflow, std::terminate (uncaught C++ exceptions, including in worker
// threads), abort(), pure virtual calls, CRT invalid-parameter errors, and the
// fatal-error paths in main.cpp. A watchdog also writes a "hang" dump (once)
// if the UI thread stops responding for 15 s, without closing the app.
//
// Not catchable in-process: __fastfail (e.g. /GS stack-cookie failures),
// TerminateProcess from outside, power loss. For those, the next launch logs a
// warning that the previous session did not exit cleanly (see
// MarkSessionStart).

#include <string>

#ifdef _WIN32
  #include <windows.h>
#endif

namespace dvcrash {

// Call once, early, on the main thread, after dvlog::Init.
void Install();

// Writes a dump + summary for an error the app caught but cannot recover from
// (e.g. an exception reaching wWinMain). Returns the summary path.
std::wstring ReportFatal(const char* reason);

// Called from the UI thread's message loop; costs one atomic store.
void Heartbeat() noexcept;

// Remembers that a session is running; on the next launch, a leftover marker
// means the last session ended without a clean exit, and that is logged.
void MarkSessionStart();
void MarkSessionCleanExit();

} // namespace dvcrash
