#include "CrashHandler.h"
#include "Log.h"

#ifdef _WIN32

#include <windows.h>
#include <dbghelp.h>
#include <psapi.h>
#include <shellapi.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>

#ifndef PS5DV_VERSION
  #define PS5DV_VERSION "dev"
#endif

// The report is written from a dedicated thread that exists before anything
// goes wrong, so it has a healthy stack (stack overflow) and is not the thread
// holding whatever lock the crash happened under. Everything it touches is
// preallocated; no heap use until the files are open.

namespace dvcrash {
namespace {

constexpr DWORD kCodeTerminate = 0xE0D50001;   // std::terminate (uncaught C++ exception)
constexpr DWORD kCodeAbort = 0xE0D50002;       // abort() / SIGABRT
constexpr DWORD kCodePureCall = 0xE0D50003;    // pure virtual function call
constexpr DWORD kCodeInvalidParam = 0xE0D50004;// CRT invalid parameter
constexpr DWORD kCodeFatal = 0xE0D50005;       // fatal error caught by the app
constexpr DWORD kCodeHang = 0xE0D50006;        // UI thread not responding
constexpr DWORD kCodeCxx = 0xE06D7363;         // MSVC C++ exception

using MiniDumpWriteDumpFn = BOOL(WINAPI*)(HANDLE, DWORD, HANDLE, MINIDUMP_TYPE,
    PMINIDUMP_EXCEPTION_INFORMATION, PMINIDUMP_USER_STREAM_INFORMATION,
    PMINIDUMP_CALLBACK_INFORMATION);
using SymInitializeWFn = BOOL(WINAPI*)(HANDLE, PCWSTR, BOOL);
using SymSetOptionsFn = DWORD(WINAPI*)(DWORD);
using SymFromAddrFn = BOOL(WINAPI*)(HANDLE, DWORD64, PDWORD64, PSYMBOL_INFO);
using SymGetLineFromAddr64Fn = BOOL(WINAPI*)(HANDLE, DWORD64, PDWORD, PIMAGEHLP_LINE64);

struct Request {
    EXCEPTION_POINTERS* pointers = nullptr;
    DWORD threadId = 0;
    DWORD code = 0;
    bool showDialog = true;
    char reason[1024] = {};
};

HMODULE g_dbghelp = nullptr;
MiniDumpWriteDumpFn g_writeDump = nullptr;
SymInitializeWFn g_symInitialize = nullptr;
SymSetOptionsFn g_symSetOptions = nullptr;
SymFromAddrFn g_symFromAddr = nullptr;
SymGetLineFromAddr64Fn g_symGetLine = nullptr;
bool g_symReady = false;

HANDLE g_requestEvent = nullptr;
HANDLE g_doneEvent = nullptr;
HANDLE g_mainThread = nullptr;
DWORD g_mainThreadId = 0;
Request g_request;
char g_pendingReason[1024] = {};  // reason for our own Raise* codes
std::atomic<DWORD> g_crashingThread{0};
std::atomic<ULONGLONG> g_heartbeat{0};
bool g_fullDump = false;

wchar_t g_crashDir[MAX_PATH] = {};
wchar_t g_markerPath[MAX_PATH] = {};
wchar_t g_lastSummary[MAX_PATH] = {};
wchar_t g_lastDump[MAX_PATH] = {};

constexpr std::size_t kTailBytes = 384 * 1024;
char g_tail[kTailBytes];
std::size_t g_tailUsed = 0;
char g_line[2048];

// SetThreadDescription is Windows 10 1607+; look it up so older SDK headers
// and systems are fine.
void NameThread(HANDLE thread, const wchar_t* name) {
    using Fn = HRESULT(WINAPI*)(HANDLE, PCWSTR);
    static const Fn fn = reinterpret_cast<Fn>(
        GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "SetThreadDescription"));
    if (fn) fn(thread, name);
}

const char* CodeName(DWORD code) {
    switch (code) {
        case EXCEPTION_ACCESS_VIOLATION: return "EXCEPTION_ACCESS_VIOLATION";
        case EXCEPTION_STACK_OVERFLOW: return "EXCEPTION_STACK_OVERFLOW";
        case EXCEPTION_ILLEGAL_INSTRUCTION: return "EXCEPTION_ILLEGAL_INSTRUCTION";
        case EXCEPTION_PRIV_INSTRUCTION: return "EXCEPTION_PRIV_INSTRUCTION";
        case EXCEPTION_INT_DIVIDE_BY_ZERO: return "EXCEPTION_INT_DIVIDE_BY_ZERO";
        case EXCEPTION_INT_OVERFLOW: return "EXCEPTION_INT_OVERFLOW";
        case EXCEPTION_IN_PAGE_ERROR: return "EXCEPTION_IN_PAGE_ERROR";
        case EXCEPTION_DATATYPE_MISALIGNMENT: return "EXCEPTION_DATATYPE_MISALIGNMENT";
        case EXCEPTION_ARRAY_BOUNDS_EXCEEDED: return "EXCEPTION_ARRAY_BOUNDS_EXCEEDED";
        case EXCEPTION_FLT_DIVIDE_BY_ZERO: return "EXCEPTION_FLT_DIVIDE_BY_ZERO";
        case EXCEPTION_FLT_INVALID_OPERATION: return "EXCEPTION_FLT_INVALID_OPERATION";
        case EXCEPTION_NONCONTINUABLE_EXCEPTION: return "EXCEPTION_NONCONTINUABLE_EXCEPTION";
        case EXCEPTION_INVALID_HANDLE: return "EXCEPTION_INVALID_HANDLE";
        case 0xC0000374: return "STATUS_HEAP_CORRUPTION";
        case 0xC0000409: return "STATUS_STACK_BUFFER_OVERRUN (fast fail)";
        case 0xC0000420: return "STATUS_ASSERTION_FAILURE";
        case kCodeCxx: return "Unhandled C++ exception";
        case kCodeTerminate: return "std::terminate";
        case kCodeAbort: return "abort()";
        case kCodePureCall: return "Pure virtual function call";
        case kCodeInvalidParam: return "CRT invalid parameter";
        case kCodeFatal: return "Fatal error";
        case kCodeHang: return "UI thread not responding (hang)";
        default: return "Unknown exception";
    }
}

// ------------------------------------------------------------ tiny file writer

struct Out {
    HANDLE file = INVALID_HANDLE_VALUE;
    void Raw(const char* text, std::size_t length) {
        if (file == INVALID_HANDLE_VALUE || !length) return;
        DWORD written = 0;
        WriteFile(file, text, static_cast<DWORD>(length), &written, nullptr);
    }
    void Printf(const char* format, ...) {
        va_list args;
        va_start(args, format);
        const int n = std::vsnprintf(g_line, sizeof(g_line), format, args);
        va_end(args);
        if (n > 0) Raw(g_line, (std::min)(static_cast<std::size_t>(n), sizeof(g_line) - 1));
    }
};

void ModuleFor(DWORD64 address, char* name, std::size_t cap, DWORD64& base) {
    name[0] = '\0';
    base = 0;
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(address), &module) || !module) {
        std::snprintf(name, cap, "?");
        return;
    }
    base = reinterpret_cast<DWORD64>(module);
    wchar_t path[MAX_PATH]{};
    GetModuleFileNameW(module, path, MAX_PATH);
    const wchar_t* file = wcsrchr(path, L'\\');
    file = file ? file + 1 : path;
    WideCharToMultiByte(CP_UTF8, 0, file, -1, name, static_cast<int>(cap), nullptr, nullptr);
}

void Describe(Out& out, DWORD64 address) {
    char module[MAX_PATH];
    DWORD64 base = 0;
    ModuleFor(address, module, sizeof(module), base);
    out.Printf("0x%016llX  %s+0x%llX", static_cast<unsigned long long>(address), module,
               static_cast<unsigned long long>(address - base));
    if (g_symReady) {
        alignas(SYMBOL_INFO) char buffer[sizeof(SYMBOL_INFO) + 512];
        auto* symbol = reinterpret_cast<SYMBOL_INFO*>(buffer);
        std::memset(buffer, 0, sizeof(buffer));
        symbol->SizeOfStruct = sizeof(SYMBOL_INFO);
        symbol->MaxNameLen = 511;
        DWORD64 displacement = 0;
        if (g_symFromAddr(GetCurrentProcess(), address, &displacement, symbol)) {
            out.Printf("  %s+0x%llX", symbol->Name, static_cast<unsigned long long>(displacement));
            IMAGEHLP_LINE64 line{};
            line.SizeOfStruct = sizeof(line);
            DWORD lineDisp = 0;
            if (g_symGetLine(GetCurrentProcess(), address, &lineDisp, &line) && line.FileName) {
                const char* file = std::strrchr(line.FileName, '\\');
                out.Printf("  (%s:%lu)", file ? file + 1 : line.FileName, line.LineNumber);
            }
        }
    }
    out.Raw("\r\n", 2);
}

#if defined(_M_X64)
// Walks a thread's stack from a CONTEXT with the x64 unwind tables. No C++
// objects here, so SEH can guard reads from a damaged stack.
int WalkStack(CONTEXT context, DWORD64* frames, int maxFrames) {
    int count = 0;
    __try {
        while (count < maxFrames && context.Rip) {
            frames[count++] = context.Rip;
            DWORD64 imageBase = 0;
            PRUNTIME_FUNCTION function = RtlLookupFunctionEntry(context.Rip, &imageBase, nullptr);
            if (!function) {
                context.Rip = *reinterpret_cast<DWORD64*>(context.Rsp);
                context.Rsp += 8;
            } else {
                PVOID handlerData = nullptr;
                DWORD64 establisher = 0;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, imageBase, context.Rip, function, &context,
                                 &handlerData, &establisher, nullptr);
            }
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {
    }
    return count;
}
#else
int WalkStack(CONTEXT, DWORD64*, int) { return 0; }
#endif

void TailSink(const char* text, std::size_t length, void*) {
    if (g_tailUsed + length >= kTailBytes) return;
    std::memcpy(g_tail + g_tailUsed, text, length);
    g_tailUsed += length;
}

void CollectTail(std::size_t lines) {
    g_tailUsed = 0;
    dvlog::CopyRecent(lines, &TailSink, nullptr);
    g_tail[g_tailUsed] = '\0';
}

void Stamp(const wchar_t* prefix, wchar_t* out, std::size_t cap) {
    SYSTEMTIME t{};
    GetLocalTime(&t);
    swprintf_s(out, cap, L"%s\\%s-%04u-%02u-%02u_%02u-%02u-%02u", g_crashDir, prefix,
               t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
}

bool WriteDump(const wchar_t* path, const Request& r) {
    if (!g_writeDump) return false;
    HANDLE file = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    MINIDUMP_EXCEPTION_INFORMATION info{};
    info.ThreadId = r.threadId;
    info.ExceptionPointers = r.pointers;
    info.ClientPointers = FALSE;
    MINIDUMP_USER_STREAM stream{};
    stream.Type = CommentStreamA;
    stream.BufferSize = static_cast<ULONG>(g_tailUsed + 1);
    stream.Buffer = g_tail;
    MINIDUMP_USER_STREAM_INFORMATION streams{1, &stream};
    auto type = static_cast<MINIDUMP_TYPE>(
        MiniDumpWithDataSegs | MiniDumpWithHandleData | MiniDumpWithThreadInfo |
        MiniDumpWithUnloadedModules | MiniDumpWithIndirectlyReferencedMemory |
        MiniDumpWithProcessThreadData | MiniDumpWithFullMemoryInfo);
    if (g_fullDump) type = static_cast<MINIDUMP_TYPE>(type | MiniDumpWithFullMemory);
    const BOOL ok = g_writeDump(GetCurrentProcess(), GetCurrentProcessId(), file, type,
                                r.pointers ? &info : nullptr, &streams, nullptr);
    CloseHandle(file);
    return ok == TRUE;
}

void WriteModules(Out& out) {
    HMODULE modules[512];
    DWORD needed = 0;
    if (!K32EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &needed)) return;
    const DWORD count = (std::min<DWORD>)(needed / sizeof(HMODULE), 512);
    out.Printf("\r\n==== Loaded modules (%lu) ====\r\n", count);
    for (DWORD i = 0; i < count; ++i) {
        wchar_t path[MAX_PATH]{};
        GetModuleFileNameW(modules[i], path, MAX_PATH);
        MODULEINFO mi{};
        K32GetModuleInformation(GetCurrentProcess(), modules[i], &mi, sizeof(mi));
        char narrow[MAX_PATH * 3];
        WideCharToMultiByte(CP_UTF8, 0, path, -1, narrow, sizeof(narrow), nullptr, nullptr);
        out.Printf("0x%016llX %8lu KB  %s\r\n",
                   static_cast<unsigned long long>(reinterpret_cast<DWORD64>(mi.lpBaseOfDll)),
                   mi.SizeOfImage / 1024, narrow);
    }
}

void WriteStack(Out& out, const CONTEXT& context) {
    DWORD64 frames[64];
    const int n = WalkStack(context, frames, 64);
    for (int i = 0; i < n; ++i) {
        out.Printf("  #%02d ", i);
        Describe(out, frames[i]);
    }
    if (!n) out.Printf("  (stack could not be walked)\r\n");
}

// Builds the .dmp and .txt for one request. Runs on the reporter thread (or
// the watchdog for hangs).
void WriteReport(const Request& r) {
    wchar_t base[MAX_PATH];
    Stamp(r.code == kCodeHang ? L"hang" : L"crash", base, MAX_PATH);
    swprintf_s(g_lastDump, L"%s.dmp", base);
    swprintf_s(g_lastSummary, L"%s.txt", base);

    if (!g_symReady && g_symInitialize) {
        wchar_t exeDir[MAX_PATH]{};
        GetModuleFileNameW(nullptr, exeDir, MAX_PATH);
        if (wchar_t* slash = wcsrchr(exeDir, L'\\')) *slash = L'\0';
        g_symSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES |
                        SYMOPT_FAIL_CRITICAL_ERRORS | SYMOPT_NO_PROMPTS);
        g_symReady = g_symInitialize(GetCurrentProcess(), exeDir, TRUE) == TRUE;
    }

    // Get the crash into the session log first (best effort, bounded wait).
    {
        char notice[1400];
        std::snprintf(notice, sizeof(notice), "%s: %s. Writing crash report.",
                      CodeName(r.code), r.reason);
        dvlog::WriteCrashNotice(notice, 750);
    }
    CollectTail(600);
    const bool dumped = WriteDump(g_lastDump, r);

    Out out;
    out.file = CreateFileW(g_lastSummary, GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                           CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    SYSTEMTIME t{};
    GetLocalTime(&t);
    out.Printf("PS5 DirectView %s %s report\r\n", PS5DV_VERSION,
               r.code == kCodeHang ? "hang" : "crash");
    out.Printf("Time:      %04u-%02u-%02u %02u:%02u:%02u (local)\r\n", t.wYear, t.wMonth, t.wDay,
               t.wHour, t.wMinute, t.wSecond);
    out.Printf("What:      %s (0x%08lX)\r\n", CodeName(r.code), r.code);
    if (r.reason[0]) out.Printf("Detail:    %s\r\n", r.reason);
    out.Printf("Thread:    %lu%s\r\n", r.threadId, r.threadId == g_mainThreadId ? " (UI/render thread)" : "");
#ifdef DIRECTVIEW_NIRE_BUILT
    const char* nire = "built in";
#else
    const char* nire = "not built";
#endif
#ifdef DIRECTVIEW_RIFE_BUILT
    const char* rife = "built in";
#else
    const char* rife = "not built";
#endif
    out.Printf("Build:     NIRE %s, RIFE %s\r\n", nire, rife);
    {
        char narrow[MAX_PATH * 3];
        WideCharToMultiByte(CP_UTF8, 0, g_lastDump, -1, narrow, sizeof(narrow), nullptr, nullptr);
        out.Printf("Dump:      %s%s\r\n", narrow, dumped ? "" : "  (FAILED to write)");
        const std::wstring logPath = dvlog::CurrentLogPath();
        WideCharToMultiByte(CP_UTF8, 0, logPath.c_str(), -1, narrow, sizeof(narrow), nullptr, nullptr);
        out.Printf("Log:       %s\r\n", narrow);
    }

    if (r.pointers && r.pointers->ExceptionRecord) {
        const EXCEPTION_RECORD& er = *r.pointers->ExceptionRecord;
        out.Printf("Address:   ");
        Describe(out, reinterpret_cast<DWORD64>(er.ExceptionAddress));
        if ((er.ExceptionCode == EXCEPTION_ACCESS_VIOLATION || er.ExceptionCode == EXCEPTION_IN_PAGE_ERROR) &&
            er.NumberParameters >= 2) {
            const ULONG_PTR op = er.ExceptionInformation[0];
            out.Printf("Access:    %s address 0x%016llX%s\r\n",
                       op == 0 ? "read from" : op == 1 ? "write to" : op == 8 ? "execute (DEP) at" : "access",
                       static_cast<unsigned long long>(er.ExceptionInformation[1]),
                       er.ExceptionInformation[1] < 0x10000 ? "  (null pointer)" : "");
        }
#if defined(_M_X64)
        if (r.pointers->ContextRecord) {
            const CONTEXT& c = *r.pointers->ContextRecord;
            out.Printf("Registers: RIP=%016llX RSP=%016llX RBP=%016llX\r\n"
                       "           RAX=%016llX RBX=%016llX RCX=%016llX RDX=%016llX\r\n"
                       "           RSI=%016llX RDI=%016llX R8 =%016llX R9 =%016llX\r\n",
                       c.Rip, c.Rsp, c.Rbp, c.Rax, c.Rbx, c.Rcx, c.Rdx, c.Rsi, c.Rdi, c.R8, c.R9);
        }
#endif
    }

    out.Printf("\r\n==== Call stack (crashing thread) ====\r\n");
    if (r.pointers && r.pointers->ContextRecord) {
        WriteStack(out, *r.pointers->ContextRecord);
    } else if (r.code == kCodeHang && g_mainThread) {
        // Hang: sample the UI thread where it is stuck right now.
        if (SuspendThread(g_mainThread) != static_cast<DWORD>(-1)) {
            CONTEXT c{};
            c.ContextFlags = CONTEXT_FULL;
            const BOOL got = GetThreadContext(g_mainThread, &c);
            if (got) WriteStack(out, c);
            ResumeThread(g_mainThread);
            if (!got) out.Printf("  (could not read the UI thread's context)\r\n");
        }
    }
    if (!g_symReady)
        out.Printf("  (no symbols: put PS5DirectView.pdb next to the exe for function names)\r\n");

    out.Printf("\r\n==== Last %zu bytes of log (oldest first) ====\r\n", g_tailUsed);
    out.Raw(g_tail, g_tailUsed);
    WriteModules(out);
    if (out.file != INVALID_HANDLE_VALUE) {
        FlushFileBuffers(out.file);
        CloseHandle(out.file);
    }
}

// MSVC C++ exception records carry the thrown object and its ThrowInfo
// (x64: offsets relative to the throwing module). This pulls out the type
// name and, for std::exception subclasses, the what() text, so the report
// says e.g. "dvtrt::TrtError: CUDA out of memory" instead of 0xE06D7363.
#pragma pack(push, 4)
struct CxxPmd { int mdisp, pdisp, vdisp; };
struct CxxCatchableType { unsigned properties; int typeRva; CxxPmd displacement; int size; int copyRva; };
struct CxxCatchableTypeArray { int count; int typeRvas[1]; };
struct CxxThrowInfo { unsigned attributes; int unwindRva; int forwardCompatRva; int catchableArrayRva; };
#pragma pack(pop)
struct CxxTypeDescriptor { const void* vftable; void* spare; char name[1]; };

void DescribeCxxException(const EXCEPTION_RECORD& er, char* out, std::size_t cap) {
    std::snprintf(out, cap, "Unhandled C++ exception");
#if defined(_M_X64)
    if (er.NumberParameters < 4 || er.ExceptionInformation[0] != 0x19930520) return;
    __try {
        char* object = reinterpret_cast<char*>(er.ExceptionInformation[1]);
        const auto* info = reinterpret_cast<const CxxThrowInfo*>(er.ExceptionInformation[2]);
        const auto base = static_cast<std::uintptr_t>(er.ExceptionInformation[3]);
        if (!object || !info || !base) return;
        const auto* types = reinterpret_cast<const CxxCatchableTypeArray*>(base + info->catchableArrayRva);
        const char* typeName = "?";
        const char* what = nullptr;
        for (int i = 0; i < types->count && i < 16; ++i) {
            const auto* type = reinterpret_cast<const CxxCatchableType*>(base + types->typeRvas[i]);
            const auto* desc = reinterpret_cast<const CxxTypeDescriptor*>(base + type->typeRva);
            if (i == 0) typeName = desc->name;
            if (!what && std::strcmp(desc->name, ".?AVexception@std@@") == 0 && type->displacement.pdisp < 0) {
                const auto* ex = reinterpret_cast<const std::exception*>(object + type->displacement.mdisp);
                what = ex->what();
            }
        }
        std::snprintf(out, cap, "Unhandled C++ exception %s%s%s", typeName, what ? ": " : "", what ? what : "");
    } __except (EXCEPTION_EXECUTE_HANDLER) {
    }
#else
    (void)er;
#endif
}

void ShowCrashDialog(const Request& r) {
    wchar_t text[2048];
    swprintf_s(text,
        L"PS5 DirectView crashed: %hs.\n%hs\n\n"
        L"A crash dump and report were saved to:\n%s\n\n"
        L"The session log is in:\n%s\n\n"
        L"Open the crash folder now?",
        CodeName(r.code), r.reason,
        g_crashDir, dvlog::LogDirectory().c_str());
    const int answer = MessageBoxW(nullptr, text, L"PS5 DirectView crashed",
                                   MB_YESNO | MB_ICONERROR | MB_SYSTEMMODAL | MB_SETFOREGROUND);
    if (answer == IDYES) {
        wchar_t args[MAX_PATH + 16];
        swprintf_s(args, L"/select,\"%s\"", g_lastSummary);
        ShellExecuteW(nullptr, L"open", L"explorer.exe", args, nullptr, SW_SHOWNORMAL);
    }
}

DWORD WINAPI ReporterThread(LPVOID) {
    WaitForSingleObject(g_requestEvent, INFINITE);
    WriteReport(g_request);
    if (g_request.showDialog) ShowCrashDialog(g_request);
    SetEvent(g_doneEvent);
    return 0;
}

// Hands a crash to the reporter thread and waits for it. Returns when the
// files are written (or after a timeout). A second crash while one is being
// reported ends the process at once.
void Report(EXCEPTION_POINTERS* pointers, DWORD code, const char* reason, bool showDialog) {
    const DWORD self = GetCurrentThreadId();
    DWORD expected = 0;
    if (!g_crashingThread.compare_exchange_strong(expected, self)) {
        if (expected == self) TerminateProcess(GetCurrentProcess(), code); // crashed inside the handler
        // Another thread is already reporting; let it finish, then die.
        if (g_doneEvent) WaitForSingleObject(g_doneEvent, 120000);
        TerminateProcess(GetCurrentProcess(), code);
    }
    g_request.pointers = pointers;
    g_request.threadId = self;
    g_request.code = code;
    g_request.showDialog = showDialog;
    strncpy_s(g_request.reason, reason ? reason : "", _TRUNCATE);
    if (g_requestEvent && g_doneEvent) {
        SetEvent(g_requestEvent);
        WaitForSingleObject(g_doneEvent, showDialog ? INFINITE : 60000);
    } else {
        WriteReport(g_request); // handler not installed yet: do it inline
    }
}

LONG WINAPI OnUnhandledException(EXCEPTION_POINTERS* pointers) {
    const DWORD code = pointers && pointers->ExceptionRecord ? pointers->ExceptionRecord->ExceptionCode : 0;
    // Our own Raise* codes carry their reason in g_pendingReason; a C++
    // exception gets its type and what() text pulled out of the record.
    if (code == kCodeCxx && !g_pendingReason[0])
        DescribeCxxException(*pointers->ExceptionRecord, g_pendingReason, sizeof(g_pendingReason));
    Report(pointers, code, g_pendingReason, true);
    return EXCEPTION_EXECUTE_HANDLER; // terminate without the Windows "stopped working" box
}

// Turns a non-exception failure (terminate, abort, ...) into an exception so
// the report has a real context and call stack. Must not hold C++ objects.
__declspec(noinline) void RaiseForReport(DWORD code) {
    __try {
        RaiseException(code, EXCEPTION_NONCONTINUABLE, 0, nullptr);
    } __except (OnUnhandledException(GetExceptionInformation())) {
    }
    TerminateProcess(GetCurrentProcess(), code);
}

void SetPendingReason(const char* text) {
    strncpy_s(g_pendingReason, text ? text : "", _TRUNCATE);
}

[[noreturn]] void OnTerminate() {
    char reason[1024] = "std::terminate called";
    if (auto current = std::current_exception()) {
        try {
            std::rethrow_exception(current);
        } catch (const std::exception& e) {
            std::snprintf(reason, sizeof(reason), "Uncaught C++ exception: %s", e.what());
        } catch (...) {
            std::snprintf(reason, sizeof(reason), "Uncaught C++ exception of unknown type");
        }
    }
    SetPendingReason(reason);
    RaiseForReport(kCodeTerminate);
    std::_Exit(3);
}

void OnPureCall() {
    SetPendingReason("Pure virtual function call (object used after it was destroyed?)");
    RaiseForReport(kCodePureCall);
}

void OnInvalidParameter(const wchar_t* expression, const wchar_t* function, const wchar_t* file,
                        unsigned int line, uintptr_t) {
    char reason[1024];
    std::snprintf(reason, sizeof(reason), "CRT invalid parameter: %ls in %ls (%ls:%u)",
                  expression ? expression : L"?", function ? function : L"?",
                  file ? file : L"?", line);
    SetPendingReason(reason);
    RaiseForReport(kCodeInvalidParam);
}

void OnAbortSignal(int) {
    SetPendingReason("abort() was called");
    RaiseForReport(kCodeAbort);
}

// Watches the UI thread heartbeat and that our filter is still installed.
DWORD WINAPI WatchdogThread(LPVOID) {
    NameThread(GetCurrentThread(), L"DirectView watchdog");
    ULONGLONG lastLoop = GetTickCount64();
    bool hangReported = false;
    bool hung = false;
    ULONGLONG hungSince = 0;
    for (;;) {
        Sleep(1000);
        if (g_crashingThread.load()) continue;
        const ULONGLONG now = GetTickCount64();
        if (now - lastLoop > 5000) g_heartbeat = now; // PC was asleep, not hung
        lastLoop = now;

        const LPTOP_LEVEL_EXCEPTION_FILTER previous = SetUnhandledExceptionFilter(OnUnhandledException);
        if (previous != OnUnhandledException) {
            char module[MAX_PATH];
            DWORD64 base = 0;
            ModuleFor(reinterpret_cast<DWORD64>(previous), module, sizeof(module), base);
            LOG_WARN("crash", "Another module (%s) replaced the crash handler; restored it.", module);
        }

        const ULONGLONG beat = g_heartbeat.load();
        if (!beat) continue;
        const ULONGLONG silent = now - beat;
        if (silent > 15000 && !hung) {
            hung = true;
            hungSince = beat;
            char reason[256];
            std::snprintf(reason, sizeof(reason), "UI/render thread has not run its message loop for %.1f s",
                          static_cast<double>(silent) / 1000.0);
            if (!hangReported) {
                hangReported = true;
                Request r;
                r.code = kCodeHang;
                r.threadId = g_mainThreadId;
                r.showDialog = false;
                strncpy_s(r.reason, reason, _TRUNCATE);
                WriteReport(r);
                LOG_ERROR("crash", "Hang report written: %s", dvlog::Utf8(g_lastSummary).c_str());
            } else {
                dvlog::WriteCrashNotice(reason, 500);
            }
        } else if (hung && silent < 2000) {
            hung = false;
            LOG_WARN("crash", "UI thread responsive again after %.1f s stall.",
                     static_cast<double>(now - hungSince) / 1000.0);
        }
    }
}

} // namespace

void Install() {
    const std::wstring dir = dvlog::CrashDirectory();
    wcsncpy_s(g_crashDir, dir.empty() ? L"." : dir.c_str(), _TRUNCATE);
    if (!dvlog::DataDirectory().empty())
        swprintf_s(g_markerPath, L"%s\\session.running", dvlog::DataDirectory().c_str());

    DWORD full = 0, size = sizeof(full);
    if (RegGetValueW(HKEY_CURRENT_USER, L"Software\\PS5DirectView", L"FullCrashDump",
                     RRF_RT_REG_DWORD, nullptr, &full, &size) == ERROR_SUCCESS)
        g_fullDump = full != 0;

    // Load dbghelp now: LoadLibrary inside a crashed process can deadlock on
    // the loader lock.
    g_dbghelp = LoadLibraryExW(L"dbghelp.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (g_dbghelp) {
        g_writeDump = reinterpret_cast<MiniDumpWriteDumpFn>(GetProcAddress(g_dbghelp, "MiniDumpWriteDump"));
        g_symInitialize = reinterpret_cast<SymInitializeWFn>(GetProcAddress(g_dbghelp, "SymInitializeW"));
        g_symSetOptions = reinterpret_cast<SymSetOptionsFn>(GetProcAddress(g_dbghelp, "SymSetOptions"));
        g_symFromAddr = reinterpret_cast<SymFromAddrFn>(GetProcAddress(g_dbghelp, "SymFromAddr"));
        g_symGetLine = reinterpret_cast<SymGetLineFromAddr64Fn>(GetProcAddress(g_dbghelp, "SymGetLineFromAddr64"));
        if (!g_symInitialize || !g_symSetOptions || !g_symFromAddr || !g_symGetLine) g_symInitialize = nullptr;
    }
    if (!g_writeDump) LOG_WARN("crash", "dbghelp.dll MiniDumpWriteDump unavailable; crashes get a text report only.");

    g_mainThreadId = GetCurrentThreadId();
    DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &g_mainThread,
                    THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, 0);

    g_requestEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    g_doneEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (HANDLE reporter = CreateThread(nullptr, 256 * 1024, ReporterThread, nullptr, 0, nullptr)) {
        NameThread(reporter, L"DirectView crash reporter");
        CloseHandle(reporter);
    } else {
        CloseHandle(g_requestEvent);
        CloseHandle(g_doneEvent);
        g_requestEvent = g_doneEvent = nullptr;
    }

    // Leave room to report a stack overflow on the UI thread.
    ULONG guarantee = 64 * 1024;
    SetThreadStackGuarantee(&guarantee);

    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    SetUnhandledExceptionFilter(OnUnhandledException);
    std::set_terminate(OnTerminate);
    _set_purecall_handler(OnPureCall);
    _set_invalid_parameter_handler(OnInvalidParameter);
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    std::signal(SIGABRT, OnAbortSignal);

    g_heartbeat = GetTickCount64();
    if (HANDLE watchdog = CreateThread(nullptr, 256 * 1024, WatchdogThread, nullptr, 0, nullptr))
        CloseHandle(watchdog);

    LOG_INFO("crash", "Crash handler ready. Dumps go to %s (%s minidump).",
             dvlog::Utf8(g_crashDir).c_str(), g_fullDump ? "full-memory" : "standard");
}

std::wstring ReportFatal(const char* reason) {
    // Build a real context for the current thread so the dump and the report
    // show where the fatal error surfaced.
    SetPendingReason(reason);
    CONTEXT context{};
    RtlCaptureContext(&context);
    EXCEPTION_RECORD record{};
    record.ExceptionCode = kCodeFatal;
#if defined(_M_X64)
    record.ExceptionAddress = reinterpret_cast<PVOID>(context.Rip);
#endif
    EXCEPTION_POINTERS pointers{&record, &context};
    Report(&pointers, kCodeFatal, reason, false);
    return g_lastSummary;
}

void Heartbeat() noexcept {
    g_heartbeat.store(GetTickCount64(), std::memory_order_relaxed);
}

void MarkSessionStart() {
    if (!g_markerPath[0]) return;
    if (GetFileAttributesW(g_markerPath) != INVALID_FILE_ATTRIBUTES) {
        char previous[512] = {};
        HANDLE f = CreateFileW(g_markerPath, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        if (f != INVALID_HANDLE_VALUE) {
            DWORD read = 0;
            ReadFile(f, previous, sizeof(previous) - 1, &read, nullptr);
            previous[read] = '\0';
            CloseHandle(f);
        }
        LOG_WARN("app", "The previous session did not exit cleanly (crash, freeze, kill or power loss). "
                        "Its log: %s. Check the crashes folder for a matching crash-*.txt; if there is none, "
                        "the process was ended in a way that can't be caught (fast fail, Task Manager, driver reset).",
                 previous[0] ? previous : "(unknown)");
    }
    HANDLE f = CreateFileW(g_markerPath, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        const std::string log = dvlog::Utf8(dvlog::CurrentLogPath());
        DWORD written = 0;
        WriteFile(f, log.data(), static_cast<DWORD>(log.size()), &written, nullptr);
        CloseHandle(f);
    }
}

void MarkSessionCleanExit() {
    if (g_markerPath[0]) DeleteFileW(g_markerPath);
}

} // namespace dvcrash

#else // !_WIN32

namespace dvcrash {
void Install() {}
std::wstring ReportFatal(const char*) { return {}; }
void Heartbeat() noexcept {}
void MarkSessionStart() {}
void MarkSessionCleanExit() {}
} // namespace dvcrash

#endif
