// Portable tests for the audio delay line and the frame-generation audio sync
// follower (no audio device needed).
#include "AudioSync.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAILED: %s\n", what); std::abort(); }
}
static bool near(double a, double b, double eps = 1e-4) { return std::fabs(a - b) <= eps; }

using namespace audiosync;

// Stereo ramp: frame i holds (i, -i) scaled down, so every frame is unique.
static std::vector<float> Ramp(std::size_t first, std::size_t frames) {
    std::vector<float> v;
    for (std::size_t i = first; i < first + frames; ++i) {
        v.push_back(static_cast<float>(i) * 0.001f);
        v.push_back(-static_cast<float>(i) * 0.001f);
    }
    return v;
}

static std::vector<float> ReadAll(AudioDelayLine& line, unsigned outCh = 2, float gain = 1.0f) {
    std::vector<float> out(line.Available() * outCh);
    line.Read(out.data(), line.Available(), outCh, gain);
    return out;
}

static void TestPassThroughUnchanged() {
    AudioDelayLine line;
    line.Configure(2, 8);
    const auto in = Ramp(0, 100);
    line.Append(in.data(), 100);
    require(line.Queued() == 100 && line.Available() == 100 && line.Hold() == 0, "no hold: everything available");
    const auto out = ReadAll(line);
    require(out == in, "no hold, gain 1: samples pass bit-exact");
    require(line.Queued() == 0, "read consumes");
}

static void TestChannelMappingAndGain() {
    AudioDelayLine line;
    line.Configure(2, 8);
    const auto in = Ramp(1, 4);
    line.Append(in.data(), 4);
    std::vector<float> out(4 * 6);
    line.Read(out.data(), 4, 6, 0.5f);
    for (int f = 0; f < 4; ++f) {
        require(near(out[f * 6 + 0], 0.5f * in[f * 2 + 0]) && near(out[f * 6 + 1], 0.5f * in[f * 2 + 1]),
                "stereo into 5.1 keeps front L/R with gain");
        for (int c = 2; c < 6; ++c) require(out[f * 6 + c] == 0.0f, "other 5.1 channels silent");
    }
    AudioDelayLine mono;
    mono.Configure(1, 8);
    const float m[3] = {0.1f, 0.2f, 0.3f};
    mono.Append(m, 3);
    std::vector<float> st(6);
    mono.Read(st.data(), 3, 2, 1.0f);
    require(st[0] == 0.1f && st[1] == 0.1f && st[4] == 0.3f && st[5] == 0.3f, "mono fills every channel");
}

// Growing the hold inserts exactly `grow` frames of silence after a fade-out,
// keeps everything else, and fades the audio back in.
static void TestGrowInsertsSilence() {
    const std::size_t fade = 8, grow = 50;
    AudioDelayLine line;
    line.Configure(2, fade);
    auto in = Ramp(1, 200);
    line.Append(in.data(), 200);
    line.SetWantedHold(grow);
    require(line.Update() && line.Hold() == grow, "grow applies at once");
    require(line.Queued() == 200 + grow && line.Available() == 200, "available unchanged by a grow");
    // Feed `grow` more frames so the held audio can come out too.
    auto more = Ramp(201, grow);
    line.Append(more.data(), grow);
    const auto out = ReadAll(line);
    require(out.size() == (200 + grow) * 2, "everything except the hold came out");
    // Fade-out on the first `fade` frames, ending near zero.
    require(near(out[0], in[0] * fade / (fade + 1.0f)), "fade-out starts near full level");
    require(std::fabs(out[(fade - 1) * 2]) < std::fabs(in[(fade - 1) * 2]) * 0.2f, "fade-out ends near zero");
    // Then `grow` frames of silence.
    for (std::size_t f = fade; f < fade + grow; ++f) require(out[f * 2] == 0.0f && out[f * 2 + 1] == 0.0f, "gap is silent");
    // Then the audio continues from frame `fade` (nothing duplicated or lost), fading in.
    const std::size_t resume = fade + grow;
    require(near(out[resume * 2], in[fade * 2] * 1.0f / (fade + 1.0f)), "fade-in starts low on the next sample");
    require(near(out[(resume + fade) * 2], in[(fade + fade) * 2]), "after the fade-in the audio is untouched");
    // 8 faded + 50 silent + input frames 9..200: the last frame out is input frame 200 (0.200).
    require(near(out[(200 + grow - 1) * 2], 0.200f), "stream is delayed by exactly the grow");
    require(line.Queued() == grow, "the hold stays queued");
}

// Shrinking cuts exactly `cut` frames once there is room for a fade-out.
static void TestShrinkCutsAudio() {
    const std::size_t fade = 8, hold = 60, target = 20;
    AudioDelayLine line;
    line.Configure(2, fade);
    line.SetWantedHold(hold);
    line.Update(true); // idle start-up: silence goes in, nothing to fade
    require(line.Hold() == hold && line.Queued() == hold, "start-up hold is silence");
    auto in = Ramp(1, 100);
    line.Append(in.data(), 100);
    ReadAll(line); // 60 silent frames + first 40 input frames go out; frames 41..100 held
    require(line.Queued() == hold, "hold kept back");
    line.SetWantedHold(target);
    // The frames staying held carry the fade-out, so a shrink that keeps some
    // hold needs no fresh audio.
    require(line.Update() && line.Hold() == target, "shrink applies at once");
    require(line.Queued() == target && line.Available() == 0, "exactly `cut` frames were removed");
    auto more = Ramp(101, 30);
    line.Append(more.data(), 30);
    require(line.Available() == 30, "fresh audio becomes available");
    const auto out = ReadAll(line);
    // Input 41..48 fade out, 49..88 are cut, 89.. fade back in.
    require(near(out[0], 0.041f * fade / (fade + 1.0f)), "fade-out on the next frames");
    require(near(out[fade * 2], 0.089f / (fade + 1.0f)), "audio resumes after the cut, fading in");
    require(near(out[(2 * fade) * 2], 0.097f), "then untouched");
    require(near(out[29 * 2], 0.110f) && line.Queued() == target, "stream is `cut` frames earlier");
}

static void TestIdleShrinkAndSkip() {
    AudioDelayLine line;
    line.Configure(2, 4);
    line.SetWantedHold(40);
    line.Update(true);
    line.SetWantedHold(0);
    require(!line.Update(false), "playing: waits for fade room");
    require(line.Update(true) && line.Hold() == 0 && line.Queued() == 0, "idle: cut at once");
    auto in = Ramp(1, 50);
    line.Append(in.data(), 50);
    line.Skip(10);
    require(line.Queued() == 40, "skip drops from the front");
    const auto out = ReadAll(line);
    require(near(out[0], 0.011f / 5.0f), "audio after a skip fades in");
    require(near(out[4 * 2], 0.015f), "fade-in lasts the fade length");
    line.Append(in.data(), 4);
    line.Compact(0);
    require(line.Queued() == 4, "compact keeps unread audio");
}

static void TestClearKeepsRequest() {
    AudioDelayLine line;
    line.Configure(2, 4);
    line.SetWantedHold(30);
    line.Update(true);
    line.Clear();
    require(line.Hold() == 0 && line.Queued() == 0 && line.WantedHold() == 30, "clear drops audio, keeps the request");
    require(line.Update(true) && line.Hold() == 30, "and re-applies it");
}

// Steady 10 ms packets at 48 kHz through a passthrough-like loop while the
// hold moves 0 -> 802 -> 400 -> 0 frames: the output never runs dry, the
// channels stay paired, and every frame added or cut is accounted for.
static void TestStreamSimulation() {
    const std::size_t packet = 480, fade = 144;
    AudioDelayLine line;
    line.Configure(2, fade);
    std::size_t in = 0, out = 0, silent = 0;
    for (int step = 0; step < 100; ++step) {
        if (step == 10) line.SetWantedHold(802);
        if (step == 40) line.SetWantedHold(400);
        if (step == 70) line.SetWantedHold(0);
        const auto p = Ramp(in + 1, packet); // left channel = index * 0.001, never 0
        line.Append(p.data(), packet);
        in += packet;
        line.Update(false);
        require(line.Hold() == line.WantedHold(), "every change applies on the next packet");
        require(line.Available() == packet, "the output gets one packet per packet in, whatever the hold");
        const auto o = ReadAll(line);
        out += o.size() / 2;
        for (std::size_t f = 0; f < o.size() / 2; ++f) {
            if (o[f * 2] == 0.0f) { ++silent; continue; }
            require(std::fabs(o[f * 2] + o[f * 2 + 1]) < 1e-6f, "channels stay paired through fades");
        }
        if (step == 99) require(near(o[o.size() - 2], static_cast<float>(in) * 0.001f, 1e-3),
                                "with no hold the newest frame comes out untouched");
    }
    require(silent == 802, "exactly the grown frames were silence");
    require(out == in, "802 frames added, 402 + 400 cut: same length out as in");
    require(line.Queued() == 0, "nothing left held");
}

static void TestFollower() {
    AudioSyncFollower f(2.0, 4000.0);
    require(f.Update(0, 0) == 0.0, "nothing to follow");
    require(near(f.Update(1000, 16.7), 16.5), "rises at once, 0.5 ms steps");
    require(near(f.Update(2000, 17.9), 16.5), "small changes ignored");
    require(near(f.Update(3000, 20.2), 20.0), "bigger rise follows");
    require(near(f.Update(4000, 0.0), 20.0), "brief pass-through keeps the delay");
    require(near(f.Update(6000, 0.0), 20.0), "still keeping");
    require(near(f.Update(7000, 19.0), 20.0), "back within the deadband resets the fall timer");
    require(near(f.Update(8000, 0.0), 20.0), "fall timer restarts");
    require(near(f.Update(11999, 0.0), 20.0), "not yet");
    require(near(f.Update(12000, 0.0), 0.0), "falls after the hold time");
    require(near(f.Update(13000, 16.7), 16.5), "rises again");
    require(near(f.Update(14000, 8.3), 16.5), "lower delay waits");
    require(near(f.Update(18000, 8.3), 8.5), "then follows");
    require(near(f.Update(19000, 1e9), kMaxDelayMs), "clamped to the maximum");
    f.Reset();
    require(f.Applied() == 0.0, "reset applies off at once");
    require(f.Update(0, std::nan("")) == 0.0, "nan is ignored");
    require(MsToFrames(16.7, 48000) == 802 && MsToFrames(0, 48000) == 0 && MsToFrames(-3, 48000) == 0, "ms to frames");
}

int main() {
    TestPassThroughUnchanged();
    TestChannelMappingAndGain();
    TestGrowInsertsSilence();
    TestShrinkCutsAudio();
    TestIdleShrinkAndSkip();
    TestClearKeepsRequest();
    TestStreamSimulation();
    TestFollower();
    std::puts("AudioSyncTests: all passed");
    return 0;
}
