#pragma once
// Portable (no GPU, no OS) building blocks that let RIFE run its GPU work off
// the render thread. Unit-tested in tests/RifePacingTests.cpp.
//
//  * AsyncWorker: one background thread that runs jobs strictly in the order
//    they were submitted and hands the results back. The render thread never
//    waits for it except on teardown (WaitIdle / Shutdown, both bounded).
//  * SlotTracker: remembers the last job that reads or writes each texture in
//    a small ring, so the render thread only copies into (or presents) a
//    texture once the GPU work that uses it has finished.
//
// Jobs get ids 1, 2, 3, ... and finish in that order, so "job N finished"
// means every job up to N has finished too.

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace rife {

class SlotTracker {
public:
    explicit SlotTracker(int count = 0) { Resize(count); }
    void Resize(int count) { lastUse_.assign(static_cast<std::size_t>(count > 0 ? count : 0), 0); }
    int Count() const { return static_cast<int>(lastUse_.size()); }
    // Job `jobId` reads or writes this slot.
    void Use(int slot, std::uint64_t jobId) {
        if (slot >= 0 && slot < Count() && jobId > lastUse_[static_cast<std::size_t>(slot)])
            lastUse_[static_cast<std::size_t>(slot)] = jobId;
    }
    // No unfinished job uses the slot, given that every job up to
    // `completedJob` has finished.
    bool IsFree(int slot, std::uint64_t completedJob) const {
        return slot >= 0 && slot < Count() && lastUse_[static_cast<std::size_t>(slot)] <= completedJob;
    }
    // A free slot other than `keepA` / `keepB` (slots the caller still needs),
    // preferring the one used longest ago. -1 when every candidate is busy.
    int Pick(std::uint64_t completedJob, int keepA = -1, int keepB = -1) const {
        int best = -1;
        for (int i = 0; i < Count(); ++i) {
            if (i == keepA || i == keepB || !IsFree(i, completedJob)) continue;
            if (best < 0 || lastUse_[static_cast<std::size_t>(i)] < lastUse_[static_cast<std::size_t>(best)]) best = i;
        }
        return best;
    }

private:
    std::vector<std::uint64_t> lastUse_;
};

template <class Job, class Result>
class AsyncWorker {
public:
    struct Done {
        std::uint64_t id = 0;
        Result result{};
    };
    // `init` runs once on the worker thread before the first job (e.g. select
    // the CUDA device). `run` does one job; it should catch its own errors
    // and report them in Result (an escaping exception gives a default
    // Result). `notify` runs on the worker thread after every finished job
    // (e.g. SetEvent), outside the lock.
    AsyncWorker(std::function<void()> init, std::function<Result(const Job&)> run, std::function<void()> notify)
        : state_(std::make_shared<State>()) {
        state_->run = std::move(run);
        state_->notify = std::move(notify);
        thread_ = std::thread([s = state_, init = std::move(init)] {
            try {
                if (init) init();
            } catch (...) {
            }
            Loop(*s);
        });
    }
    ~AsyncWorker() { Shutdown(std::chrono::milliseconds(5000)); }
    AsyncWorker(const AsyncWorker&) = delete;
    AsyncWorker& operator=(const AsyncWorker&) = delete;

    // Queues a job and returns its id (never 0).
    std::uint64_t Submit(Job job) {
        std::uint64_t id;
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            id = ++state_->submitted;
            state_->pending.emplace_back(id, std::move(job));
        }
        state_->wake.notify_one();
        return id;
    }
    // Takes the oldest finished result, if any. Never blocks on GPU work.
    bool Poll(Done& out) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->done.empty()) return false;
        out = std::move(state_->done.front());
        state_->done.pop_front();
        return true;
    }
    // Id of the newest finished job (0 = none yet).
    std::uint64_t Completed() const {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return state_->completed;
    }
    bool Idle() const {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return state_->completed == state_->submitted;
    }
    // Waits until every submitted job has finished. False on timeout (the GPU
    // stopped responding); the jobs keep running.
    bool WaitIdle(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(state_->mutex);
        return state_->finished.wait_for(lock, timeout, [&] {
            return state_->completed == state_->submitted || state_->exited;
        });
    }
    // Drops queued jobs, lets the running one finish and stops the thread.
    // False when the running job did not finish in time: the thread is then
    // detached and keeps its own state alive until the job returns, so
    // anything the job touches must stay alive too (leak it).
    bool Shutdown(std::chrono::milliseconds timeout) {
        if (!thread_.joinable()) return true;
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            state_->stop = true;
            state_->pending.clear();
        }
        state_->wake.notify_all();
        bool exited;
        {
            std::unique_lock<std::mutex> lock(state_->mutex);
            exited = state_->finished.wait_for(lock, timeout, [&] { return state_->exited; });
        }
        if (exited) thread_.join();
        else thread_.detach();
        return exited;
    }

private:
    struct State {
        mutable std::mutex mutex;
        std::condition_variable wake, finished;
        std::deque<std::pair<std::uint64_t, Job>> pending;
        std::deque<Done> done;
        std::uint64_t submitted = 0, completed = 0;
        bool stop = false, exited = false;
        std::function<Result(const Job&)> run;
        std::function<void()> notify;
    };

    static void Loop(State& s) {
        for (;;) {
            std::pair<std::uint64_t, Job> item;
            {
                std::unique_lock<std::mutex> lock(s.mutex);
                s.wake.wait(lock, [&] { return s.stop || !s.pending.empty(); });
                if (s.stop) {
                    s.exited = true;
                    s.finished.notify_all();
                    return;
                }
                item = std::move(s.pending.front());
                s.pending.pop_front();
            }
            Done d;
            d.id = item.first;
            try {
                d.result = s.run(item.second);
            } catch (...) {
                d.result = Result{};
            }
            {
                std::lock_guard<std::mutex> lock(s.mutex);
                s.done.push_back(std::move(d));
                s.completed = item.first;
            }
            s.finished.notify_all();
            if (s.notify) s.notify();
        }
    }

    std::shared_ptr<State> state_;
    std::thread thread_;
};

} // namespace rife
