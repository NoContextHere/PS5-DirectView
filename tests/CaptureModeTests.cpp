// Capture mode choice (src/CaptureModes.h): grouping a card's modes for the
// picker, matching the user's choice, the order modes are tried in and the
// note shown when the choice can't be used. Portable, no capture card needed.

#include "CaptureModes.h"
#include "FrameGeneration.h"
#include "experimental/rife/RifePacer.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace capmode;

static int failures = 0;
static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// What an MS2130-class card reports, already ranked best first the way
// Capture.cpp's ModeScore does (1080p60 first, uncompressed before MJPEG).
static std::vector<Mode> TypicalCard() {
    return {
        {1920, 1080, 60000, "YUY2"}, {1920, 1080, 60000, "MJPG"}, {1280, 720, 60000, "YUY2"},
        {1280, 720, 60000, "MJPG"},  {1920, 1080, 50000, "MJPG"}, {3840, 2160, 30000, "MJPG"},
        {1920, 1080, 30000, "YUY2"}, {1920, 1080, 30000, "MJPG"}, {2560, 1440, 30000, "MJPG"},
        {1280, 720, 30000, "MJPG"},  {1920, 1080, 59940, "MJPG"}, {640, 480, 60000, "YUY2"},
        {1920, 1080, 10000, "YUY2"}, {1920, 1080, 120000, "MJPG"},
    };
}

static void TestRates() {
    require(FpsMilli(60.0) == 60000, "60 fps");
    require(FpsMilli(60000, 1001) == 59940, "59.94 from 60000/1001");
    require(FpsMilli(10000000, 166666) == 60000, "60.0002 rounds to 60");
    require(FpsMilli(30000, 1001) == 29970, "29.97");
    require(FpsMilli(1, 0) == 0 && FpsMilli(0.0) == 0 && FpsMilli(-5.0) == 0, "no rate");
    require(SameRate(60000, 60000) && SameRate(60000, 60002), "same rate within 0.02 fps");
    require(!SameRate(60000, 59940), "60 and 59.94 are different rates");
    require(RateText(60000) == "60" && RateText(120000) == "120", "whole rates");
    require(RateText(59940) == "59.94" && RateText(29970) == "29.97", "NTSC rates");
    require(RateText(23976) == "23.98", "film rate rounds to 2 decimals");
    require(RateText(29500) == "29.5", "trailing zero trimmed");
}

static void TestRequest() {
    Request r;
    require(r.IsAuto() && r.AnySize() && r.AnyRate(), "default is Auto");
    require(Describe(r) == "Auto", "Auto text");
    r = {1920, 1080, 60000};
    require(!r.IsAuto(), "full choice isn't Auto");
    require(Describe(r) == "1920\xC3\x97" "1080 \xC2\xB7 60 fps", "full choice text");
    require(Describe(Request{1920, 1080, 0}) == "1920\xC3\x97" "1080 \xC2\xB7 any frame rate", "size only text");
    require(Describe(Request{0, 0, 120000}) == "any resolution \xC2\xB7 120 fps", "rate only text");
    require(Describe(Mode{1920, 1080, 59940, "MJPG"}) == "1920\xC3\x97" "1080 \xC2\xB7 59.94 fps \xC2\xB7 MJPEG",
            "mode text names MJPEG");

    // Registry values: half a size or nonsense means "no preference" for that part.
    require(Sanitize({1920, 0, 60000}) == (Request{0, 0, 60000}), "half a size is dropped");
    require(Sanitize({99999, 1080, 0}) == (Request{0, 0, 0}), "huge size is dropped");
    require(Sanitize({1920, 1080, 5000000}) == (Request{1920, 1080, 0}), "absurd rate is dropped");
    require(Sanitize({2560, 1440, 120000}) == (Request{2560, 1440, 120000}), "valid choice kept");
}

static void TestMatchingAndOrder() {
    const auto modes = TypicalCard();
    std::vector<std::size_t> order;

    // Auto: every mode, in the card's ranking, nothing moved.
    require(TryOrder(modes, {}, order) == modes.size(), "Auto matches every mode");
    bool same = order.size() == modes.size();
    for (std::size_t i = 0; same && i < order.size(); ++i) same = order[i] == i;
    require(same, "Auto keeps the ranking");

    // 1080p30: both formats first (YUY2 before MJPEG, as ranked), then the rest.
    const std::size_t n = TryOrder(modes, {1920, 1080, 30000}, order);
    require(n == 2, "two 1080p30 variants");
    require(order.size() == modes.size(), "fallback keeps every mode");
    require(order[0] == 6 && order[1] == 7, "1080p30 YUY2 then MJPEG");
    require(order[2] == 0, "fallback starts with the card's best mode");

    // Rate only: 120 fps at any size.
    require(TryOrder(modes, {0, 0, 120000}, order) == 1 && order[0] == 13, "120 fps at any size");
    // Size only: every 1440p mode.
    require(TryOrder(modes, {2560, 1440, 0}, order) == 1 && order[0] == 8, "1440p at any rate");
    // 60 is not 59.94.
    require(TryOrder(modes, {1920, 1080, 59940}, order) == 1 && order[0] == 10, "59.94 picks only 59.94");
    // Not offered: nothing matches, the fallback is the card's own ranking.
    require(TryOrder(modes, {3840, 2160, 60000}, order) == 0 && order[0] == 0, "4K60 not offered");

    require(FirstMatch(modes, {1280, 720, 0}) == &modes[2], "best 720p mode");
    require(Offered(modes, {3840, 2160, 30000}) && !Offered(modes, {3840, 2160, 60000}), "offered");
}

static void TestPickerLists() {
    const auto modes = TypicalCard();
    const auto sizes = Sizes(modes);
    const std::vector<Size> wantSizes{{3840, 2160}, {2560, 1440}, {1920, 1080}, {1280, 720}, {640, 480}};
    require(sizes == wantSizes, "distinct sizes, largest first");
    require(Sizes({{1920, 1200, 60000, "YUY2"}, {2048, 1125, 60000, "YUY2"}, {1920, 1080, 60000, "YUY2"}})[0].width ==
                2048, "more pixels first");
    require(Sizes({{1600, 900, 60000, ""}, {1440, 1000, 60000, ""}})[0].width == 1600, "wider first on equal pixels");

    const std::vector<unsigned> at1080 = Rates(modes, 1920, 1080);
    const std::vector<unsigned> want1080{120000, 60000, 59940, 50000, 30000, 10000};
    require(at1080 == want1080, "1080p rates, fastest first, 60 and 59.94 both listed");
    require(Rates(modes, 3840, 2160) == std::vector<unsigned>{30000}, "4K rates");
    const auto any = Rates(modes, 0, 0);
    require(any.size() == 6 && any.front() == 120000 && any.back() == 10000, "rates at any size");
    require(Rates({{1920, 1080, 60000, "A"}, {1920, 1080, 60001, "B"}}, 1920, 1080).size() == 1,
            "near-identical rates listed once");
    require(Rates(modes, 1024, 768).empty(), "no rates at a size the card lacks");
}

static void TestPicking() {
    const auto modes = TypicalCard();
    // 1080p60 chosen, then 4K picked: 4K has no 60, so the rate goes back to Auto.
    Request r{1920, 1080, 60000};
    r = WithSize(r, modes, 3840, 2160);
    require(r == (Request{3840, 2160, 0}), "rate the new size lacks goes back to any");
    // 1080p30 chosen, then 720p picked: 720p has 30, so it stays.
    r = WithSize({1920, 1080, 30000}, modes, 1280, 720);
    require(r == (Request{1280, 720, 30000}), "rate the new size has stays");
    // Back to any size keeps the rate (every rate is offered at some size).
    r = WithSize({1280, 720, 30000}, modes, 0, 0);
    require(r == (Request{0, 0, 30000}), "any size keeps the rate");
    require(WithSize({0, 0, 0}, modes, 1920, 0) == (Request{0, 0, 0}), "half a size is any size");
    require(WithRate({1920, 1080, 60000}, 0) == (Request{1920, 1080, 0}), "Auto rate");
    require(WithRate({1920, 1080, 0}, 120000) == (Request{1920, 1080, 120000}), "pick a rate");
}

static void TestNotes() {
    const auto modes = TypicalCard();
    require(FallbackNote(modes, {}, 0).empty(), "Auto never has a note");
    require(FallbackNote(modes, {1920, 1080, 30000}, 6).empty(), "met: no note");
    require(FallbackNote(modes, {1920, 1080, 30000}, 7).empty(), "met with the other format: no note");
    const std::string missing = FallbackNote(modes, {3840, 2160, 60000}, 0);
    require(missing.find("isn't offered") != std::string::npos, "not offered note");
    require(missing.find("3840\xC3\x97" "2160 \xC2\xB7 60 fps") != std::string::npos, "note names the choice");
    require(missing.find("1920\xC3\x97" "1080 \xC2\xB7 60 fps \xC2\xB7 YUY2") != std::string::npos,
            "note names what the card sends instead");
    const std::string failed = FallbackNote(modes, {1920, 1080, 30000}, 0);
    require(failed.find("could not be set up") != std::string::npos, "offered but failed note");
    require(FallbackNote(modes, {1920, 1080, 30000}, 99).empty(), "no mode in use: no note");
}

// Which capture rates the frame generators can work with (the picker warns
// about the others).
static void TestFrameGenerationRates() {
    require(FrameGenerationCadence::SupportsRate(60.0) && FrameGenerationCadence::SupportsRate(59.94),
            "built-in interpolator: 60 and 59.94");
    require(!FrameGenerationCadence::SupportsRate(30.0) && !FrameGenerationCadence::SupportsRate(120.0) &&
                !FrameGenerationCadence::SupportsRate(50.0),
            "built-in interpolator: not 30, 50 or 120");
    for (double fps : {23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0, 100.0, 119.88, 120.0})
        require(rife::SupportedCaptureRate(fps), "RIFE supported rate");
    for (double fps : {10.0, 15.0, 20.0, 40.0, 75.0, 90.0, 144.0})
        require(!rife::SupportedCaptureRate(fps), "RIFE unsupported rate");
    // Every supported rate gets a real cadence decision, never "not supported".
    for (double fps : {24.0, 30.0, 60.0, 120.0}) {
        const auto d = rife::DecideCadence(fps, rife::PhaseState::FullRate, 240.0);
        require(d.kind != rife::CadenceKind::PassThrough, "supported rate generates on a fast display");
    }
    require(std::string(rife::DecideCadence(75.0, rife::PhaseState::FullRate, 240.0).why).find("not supported") !=
                std::string::npos,
            "unsupported rate says so");
}

int main() {
    TestRates();
    TestRequest();
    TestMatchingAndOrder();
    TestPickerLists();
    TestPicking();
    TestNotes();
    TestFrameGenerationRates();
    if (failures) {
        std::fprintf(stderr, "%d capture mode check(s) failed\n", failures);
        return 1;
    }
    std::printf("Capture mode tests passed\n");
    return 0;
}
