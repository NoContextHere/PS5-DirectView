#pragma once

// Capture card modes: the resolutions and frame rates a UVC capture card can
// be told to send over USB, and the user's choice among them (Settings >
// Video & audio > Capture mode). Portable, with no Windows or Media
// Foundation types, so tests/CaptureModeTests.cpp runs anywhere. Capture.cpp
// turns Media Foundation's native media types into capmode::Mode.
//
// The card's USB mode is not the PS5's HDMI output: the card scales and drops
// frames to fit the mode it is given. The PS5's own output is set on the PS5
// (Settings > Screen and Video).
//
// Text is UTF-8 ("1920×1080 · 60 fps"); the UI widens it.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace capmode {

// Frame rates are kept as frames per 1000 s: 60 fps = 60000, 59.94 = 59940.
inline unsigned FpsMilli(double fps) {
    if (!std::isfinite(fps) || fps <= 0.0 || fps > 1000.0) return 0;
    return static_cast<unsigned>(std::lround(fps * 1000.0));
}
inline unsigned FpsMilli(std::uint32_t numerator, std::uint32_t denominator) {
    return denominator ? FpsMilli(static_cast<double>(numerator) / denominator) : 0;
}
inline double Fps(unsigned fpsMilli) { return fpsMilli / 1000.0; }

// The same rate to within 0.02 fps: 60 and 59.94 stay apart, while 60 and the
// 60.0002 some drivers report (10000000/166666) count as one.
inline bool SameRate(unsigned a, unsigned b) { return (a > b ? a - b : b - a) <= 20; }

constexpr unsigned kMaxSide = 16384;
constexpr unsigned kMaxFpsMilli = 1000000; // 1000 fps

// What the user asked the capture card to send. Zero means "no preference":
// a request with neither a size nor a rate is Auto, DirectView's own pick
// (lowest latency, see ModeScore in Capture.cpp).
struct Request {
    unsigned width = 0, height = 0; // 0 x 0 = any resolution
    unsigned fpsMilli = 0;          // 0 = any frame rate
    bool AnySize() const { return width == 0 || height == 0; }
    bool AnyRate() const { return fpsMilli == 0; }
    bool IsAuto() const { return AnySize() && AnyRate(); }
    bool operator==(const Request&) const = default;
};

// Values read back from the registry: half a size or out-of-range numbers
// mean "no preference" for that part.
inline Request Sanitize(Request r) {
    if (r.width == 0 || r.height == 0 || r.width > kMaxSide || r.height > kMaxSide) r.width = r.height = 0;
    if (r.fpsMilli > kMaxFpsMilli) r.fpsMilli = 0;
    return r;
}

// One mode the device offers. The same size and rate can appear several
// times with different pixel formats.
struct Mode {
    unsigned width = 0, height = 0, fpsMilli = 0;
    std::string format; // the device's pixel format: "MJPG", "YUY2", "NV12", "RGB32", ...
    bool operator==(const Mode&) const = default;
};

inline bool Matches(const Request& r, const Mode& m) {
    return (r.AnySize() || (m.width == r.width && m.height == r.height)) &&
           (r.AnyRate() || SameRate(m.fpsMilli, r.fpsMilli));
}

// The order to try a device's modes in for a request. `modes` is every native
// mode, best first (Capture.cpp ranks them for low latency). The modes that
// match the request keep that order and come first; the others follow as the
// fallback when none of them can be set up. Returns how many leading entries
// of `order` match.
inline std::size_t TryOrder(const std::vector<Mode>& modes, const Request& r, std::vector<std::size_t>& order) {
    order.clear();
    for (std::size_t i = 0; i < modes.size(); ++i)
        if (Matches(r, modes[i])) order.push_back(i);
    const std::size_t matching = order.size();
    for (std::size_t i = 0; i < modes.size(); ++i)
        if (!Matches(r, modes[i])) order.push_back(i);
    return matching;
}

// The mode a request would use (the best matching one), or null.
inline const Mode* FirstMatch(const std::vector<Mode>& modes, const Request& r) {
    for (const Mode& m : modes)
        if (Matches(r, m)) return &m;
    return nullptr;
}
inline bool Offered(const std::vector<Mode>& modes, const Request& r) { return FirstMatch(modes, r) != nullptr; }

struct Size {
    unsigned width = 0, height = 0;
    bool operator==(const Size&) const = default;
};

// The distinct resolutions, most pixels first (the wider one first on a tie).
inline std::vector<Size> Sizes(const std::vector<Mode>& modes) {
    std::vector<Size> sizes;
    for (const Mode& m : modes) {
        if (!m.width || !m.height) continue;
        const Size s{m.width, m.height};
        bool seen = false;
        for (const Size& t : sizes) seen = seen || t == s;
        if (!seen) sizes.push_back(s);
    }
    for (std::size_t i = 1; i < sizes.size(); ++i) // insertion sort: a few dozen entries at most
        for (std::size_t j = i; j > 0; --j) {
            const auto pa = static_cast<std::uint64_t>(sizes[j - 1].width) * sizes[j - 1].height;
            const auto pb = static_cast<std::uint64_t>(sizes[j].width) * sizes[j].height;
            if (pb > pa || (pb == pa && sizes[j].width > sizes[j - 1].width)) std::swap(sizes[j - 1], sizes[j]);
            else break;
        }
    return sizes;
}

// The distinct frame rates offered at width x height (at any resolution when
// either is 0), fastest first.
inline std::vector<unsigned> Rates(const std::vector<Mode>& modes, unsigned width, unsigned height) {
    const bool anySize = width == 0 || height == 0;
    std::vector<unsigned> rates;
    for (const Mode& m : modes) {
        if (!m.fpsMilli || (!anySize && (m.width != width || m.height != height))) continue;
        bool seen = false;
        for (unsigned r : rates) seen = seen || SameRate(r, m.fpsMilli);
        if (!seen) rates.push_back(m.fpsMilli);
    }
    for (std::size_t i = 1; i < rates.size(); ++i)
        for (std::size_t j = i; j > 0 && rates[j] > rates[j - 1]; --j) std::swap(rates[j - 1], rates[j]);
    return rates;
}

// The request after the user picks a resolution (0 x 0 = any): the frame rate
// stays when the new resolution offers it, otherwise it goes back to any.
inline Request WithSize(Request r, const std::vector<Mode>& modes, unsigned width, unsigned height) {
    r.width = width;
    r.height = height;
    if (r.AnySize()) r.width = r.height = 0;
    if (!r.AnyRate()) {
        bool offered = false;
        for (unsigned rate : Rates(modes, r.width, r.height)) offered = offered || SameRate(rate, r.fpsMilli);
        if (!offered) r.fpsMilli = 0;
    }
    return r;
}

inline Request WithRate(Request r, unsigned fpsMilli) {
    r.fpsMilli = fpsMilli;
    return r;
}

// ------------------------------------------------------------------ text

// "60", "120", "59.94", "29.97", "23.98", "29.5"
inline std::string RateText(unsigned fpsMilli) {
    if (fpsMilli % 1000 == 0) return std::to_string(fpsMilli / 1000);
    char text[32];
    std::snprintf(text, sizeof(text), "%.2f", fpsMilli / 1000.0);
    std::string s = text;
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    return s;
}

inline std::string SizeText(unsigned width, unsigned height) {
    return std::to_string(width) + "\xC3\x97" + std::to_string(height); // ×
}

// The pixel format as people know it.
inline std::string FormatName(const std::string& format) { return format == "MJPG" ? "MJPEG" : format; }

constexpr const char* kDot = " \xC2\xB7 "; // " · "

// "Auto", "1920×1080 · 60 fps", "1920×1080 · any frame rate", "any resolution · 120 fps"
inline std::string Describe(const Request& r) {
    if (r.IsAuto()) return "Auto";
    return (r.AnySize() ? std::string("any resolution") : SizeText(r.width, r.height)) + kDot +
           (r.AnyRate() ? std::string("any frame rate") : RateText(r.fpsMilli) + " fps");
}

// "1920×1080 · 60 fps · MJPEG"
inline std::string Describe(const Mode& m) {
    std::string s = SizeText(m.width, m.height) + kDot + RateText(m.fpsMilli) + " fps";
    if (!m.format.empty()) s += kDot + FormatName(m.format);
    return s;
}

// What became of a request once the device runs modes[used]. Empty when the
// request was met or was Auto: anything else is said on screen, never
// swallowed.
inline std::string FallbackNote(const std::vector<Mode>& modes, const Request& r, std::size_t used) {
    if (r.IsAuto() || used >= modes.size() || Matches(r, modes[used])) return {};
    return Describe(r) + (Offered(modes, r) ? " could not be set up on this capture card"
                                            : " isn't offered by this capture card") +
           ", so it sends " + Describe(modes[used]) + " (Auto) instead.";
}

} // namespace capmode
