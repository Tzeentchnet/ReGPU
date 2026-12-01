#include "lifecycle.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <mutex>

namespace
{
// False until Stop: calls made before Start behave as they did before Stop existed, rather than
// being dropped. Start cannot run after Stop, so the flag is never cleared.
std::atomic<bool> g_stopping{ false };
std::mutex g_mutex;
std::condition_variable g_cv;
}

void ReGpuRequestStop()
{
    {
        // Set under the waiters' lock: one that has just found the flag clear is then already
        // waiting when the notification comes, instead of sleeping out its whole timeout.
        std::lock_guard lock(g_mutex);
        g_stopping.store(true, std::memory_order_release);
    }
    g_cv.notify_all();
}

bool ReGpuStopping()
{
    return g_stopping.load(std::memory_order_acquire);
}

bool ReGpuWaitForStop(std::chrono::milliseconds timeout)
{
    std::unique_lock lock(g_mutex);
    return g_cv.wait_for(lock, timeout, [] { return ReGpuStopping(); });
}

std::chrono::milliseconds ReGpuStopTimeout()
{
    static const char* env = getenv("REGPU_STOP_TIMEOUT_MS");
    return std::chrono::milliseconds(env ? std::clamp(atoi(env), 0, 600000) : 2000);
}
