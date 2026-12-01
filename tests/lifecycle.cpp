#include <atomic>
#include <chrono>
#include <cstring>
#include <future>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

#if REGPU_REXGLUE
#include <rex/ppc/context.h>
#else
#include <ppc_context.h>
#endif

#include "regpu/driver.h"
#include "regpu/regpu.h"

namespace
{
std::mutex g_mutex;
std::vector<std::thread> g_threads;
std::atomic<int> g_created{ 0 };
std::atomic<int> g_joined{ 0 };
std::atomic<int> g_joinCalls{ 0 };
// --stuck-guest-thread: the interrupt thread is held, as if in a guest callback that never returns,
// until the test releases it.
bool g_holdInterruptThread = false;
std::promise<void> g_releaseInterruptThread;
std::shared_future<void> g_interruptThreadReleased = g_releaseInterruptThread.get_future().share();

void CreateThread(const char* name, void (*body)(PPCContext&))
{
    std::lock_guard lock(g_mutex);
    g_created++;
    const bool hold = g_holdInterruptThread && strcmp(name, "gpu vblank irq") == 0;
    g_threads.emplace_back([body, hold] {
        if (hold)
            g_interruptThreadReleased.wait();
        PPCContext context{};
        body(context);
    });
}

void JoinCreatedThreads()
{
    std::vector<std::thread> threads;
    {
        std::lock_guard lock(g_mutex);
        threads.swap(g_threads);
    }
    for (auto& thread : threads)
        thread.join();
    g_joined += int(threads.size());
}

void JoinThreads()
{
    g_joinCalls++;
    JoinCreatedThreads();
}
}

int main(int argc, char** argv)
{
    _putenv_s("REGPU_HEADLESS", "1");
    _putenv_s("REGPU_LOG_ASYNC", "1");
    const std::string_view mode = argc == 2 ? argv[1] : "";
    g_holdInterruptThread = mode == "--stuck-guest-thread";
    if (g_holdInterruptThread)
        _putenv_s("REGPU_STOP_TIMEOUT_MS", "200");

    regpu::Stop();
    // Calls before Start are not dropped (SCRATCH_REG0: a register with no side effects).
    constexpr uint32_t kScratchReg0 = 0x0578;
    regpu::driver::WriteRegister(kScratchReg0, 0x12345678);
    const bool writeBeforeStart = regpu::driver::ReadRegister(kScratchReg0) == 0x12345678;
    const bool withoutHostJoin = mode == "--without-host-join";
    regpu::GetHost().createThread = CreateThread;
    regpu::GetHost().joinThreads = withoutHostJoin ? nullptr : JoinThreads;
    regpu::Start();
    if (mode == "--without-stop")
    {
        // Exit without Stop: owned threads are detached at static destruction, not std::terminate.
        // The wait lets the vblank thread construct its function-local statics first: a process that
        // ends during that first pass races static destruction whether or not this change is applied.
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        return 0;
    }
    regpu::driver::SetInterruptCallback(0, 0);
    if (g_holdInterruptThread)
    {
        // Stop gives up on the held thread at the deadline instead of waiting for it, and does not ask
        // the host to join it.
        const auto start = std::chrono::steady_clock::now();
        regpu::Stop();
        const auto elapsed = std::chrono::steady_clock::now() - start;
        const bool bounded = elapsed >= std::chrono::milliseconds(200) && elapsed < std::chrono::seconds(5);
        g_releaseInterruptThread.set_value();
        JoinCreatedThreads();
        return writeBeforeStart && bounded && g_created == 2 && g_joined == 2 && g_joinCalls == 0 ? 0 : 1;
    }

    std::thread first([] { regpu::Stop(); });
    std::thread second([] { regpu::Stop(); });
    first.join();
    second.join();
    regpu::Stop();
    regpu::driver::SetInterruptCallback(1, 1);
    // Calls after Stop are.
    regpu::driver::WriteRegister(kScratchReg0, 0x9ABCDEF0);
    const bool writeAfterStopDropped = regpu::driver::ReadRegister(kScratchReg0) == 0x12345678;
    if (withoutHostJoin)
        JoinCreatedThreads();

    const int expectedJoinCalls = withoutHostJoin ? 0 : 1;
    return writeBeforeStart && writeAfterStopDropped && g_created == 2 && g_joined == 2 &&
                   g_joinCalls == expectedJoinCalls
               ? 0
               : 1;
}
