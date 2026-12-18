// system_memory_linux_tests.cpp - Linux only (GB10 / DGX Spark): the machine's numbers for the start's memory plan
// (src/gpu/system_memory_linux.h) from /proc/meminfo, the CUDA pool and the container's cgroup limit, and the plan
// (src/engine/memplan.h) on unified machines: GPU block and pinned memory come out of one pool, the advice about the
// NVIDIA app's GPU share does not apply. CPU only, no model; the last part reads this machine's /proc/meminfo.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "src/engine/memplan.h"
#include "src/gpu/system_memory_linux.h"

namespace {

long long g_checks = 0, g_fails = 0;
bool expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok && ++g_fails <= 40) std::printf("  FAIL %s\n", what);
    return ok;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

using namespace fp4;
using namespace fp4::engine;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kMiB = 1024.0 * 1024.0;
constexpr uint64_t kKiB = 1024;

// A DGX Spark, 2026-12-19, with a Nibbler server running (cudaMemGetInfo said free 40.19 GiB of 123.18 GiB: MemFree
// and MemTotal to the KiB)
constexpr const char* kSparkMeminfo =
    "MemTotal:       129167404 kB\n"
    "MemFree:        42280644 kB\n"
    "MemAvailable:   44202552 kB\n"
    "Buffers:           73420 kB\n"
    "Cached:         26632612 kB\n"
    "SwapCached:            0 kB\n"
    "HugePages_Total:       0\n"
    "Hugepagesize:       2048 kB\n";

// An idle Spark: most of the pool free, a little page cache
constexpr const char* kIdleMeminfo =
    "MemTotal:       129167404 kB\n"
    "MemFree:        120000000 kB\n"
    "MemAvailable:   124000000 kB\n";

// After reading 60 GB of files: the page cache holds the pool, which the GPU driver does not reclaim (cudaMalloc and
// cudaMemGetInfo see MemFree), while the kernel would hand it to ordinary (and pinned) allocations
constexpr const char* kCachedMeminfo =
    "MemTotal:       129167404 kB\n"
    "MemFree:        20000000 kB\n"
    "MemAvailable:   122000000 kB\n";

void test_parse() {
    std::printf("/proc/meminfo, no CUDA context\n");
    const SystemMemory m = gpu::linux_system_memory(kSparkMeminfo, "max\n", "309760000\n", 0, 0);
    expect(m.unified, "unified");
    expect(m.share == 129167404 * kKiB, "share: MemTotal");
    expect(m.share_used == (129167404ull - 42280644ull) * kKiB, "share used: MemTotal - MemFree (cudaMemGetInfo's)");
    expect(m.ram_total == 129167404 * kKiB, "RAM: MemTotal");
    expect(m.ram_free == 44202552 * kKiB, "free RAM: MemAvailable");
    expect(m.ram_installed == 129167404 * kKiB, "installed: MemTotal (the pool is all of it, no carve-out to add)");
    expect(m.shared_segment == 0 && m.shared_used == 0, "no shared segment: no limit");

    std::printf("with a CUDA context: the pool as CUDA reports it\n");
    const SystemMemory c = gpu::linux_system_memory(kSparkMeminfo, "", "", 132267421696ull, 43155947520ull);
    expect(c.share == 132267421696ull, "share: cudaMemGetInfo total");
    expect(c.share_used == 132267421696ull - 43155947520ull, "share used: total - free");
    expect(c.ram_free == 44202552 * kKiB, "free RAM still MemAvailable");

    std::printf("the container's cgroup limit\n");
    const SystemMemory g = gpu::linux_system_memory(kIdleMeminfo, "68719476736\n", "4294967296\n", 0, 0);
    expect(g.ram_total == 68719476736ull, "RAM capped at memory.max");
    expect(g.ram_free == 68719476736ull - 4294967296ull, "free RAM: memory.max - memory.current");
    expect(g.share == 129167404 * kKiB, "the GPU pool stays the machine's");
    const SystemMemory g2 = gpu::linux_system_memory(kSparkMeminfo, "137438953472\n", "1073741824\n", 0, 0);
    expect(g2.ram_free == 44202552 * kKiB, "a limit above the machine: MemAvailable");
    expect(g2.ram_total == 129167404 * kKiB, "a limit above the machine: MemTotal");
    const SystemMemory g3 = gpu::linux_system_memory(kIdleMeminfo, "8589934592\n", "9663676416\n", 0, 0);
    expect(g3.ram_free == 1, "over the limit: 1 byte free (0 would mean unknown)");

    std::printf("unknowns\n");
    const SystemMemory u = gpu::linux_system_memory("", "", "", 0, 0);
    expect(u.share == 0 && u.ram_free == 0 && u.ram_total == 0, "no meminfo: zeros (the plan then tests nothing)");
    const SystemMemory v = gpu::linux_system_memory("MemTotal: 1000 kB\nMemFree: 400 kB\n", "", "", 0, 0);
    expect(v.share == 1000 * kKiB && v.share_used == 600 * kKiB, "old kernel without MemAvailable: the pool");
    expect(v.ram_free == 0, "old kernel without MemAvailable: free RAM unknown");
}

// The agent config the Sparks serve (--ctx 262144 --slots 8 --kv-gib 24 --qsa-key16 --copy-wide 128): a block of
// ~26 GiB besides the pool, the tables 20.33 GiB pinned, ~77 MB per snapshot.
PoolAsk agent_config(double kv_gib) {
    PoolAsk a;
    a.device_fixed = 26.0 * kGiB;
    a.page_cost = 21760.0 * 256 + 4096.0 * 4;
    a.pinned_tables = 20.33 * kGiB;
    a.pinned_buffers = 96 * kMiB + 8.0 * 262144 * 4 + 64 * kMiB;
    a.snapshot_bytes = 76.8 * kMiB;
    a.kv_gib = kv_gib;
    return a;
}

void test_plan() {
    std::printf("plan on an idle Spark\n");
    const SystemMemory idle = gpu::linux_system_memory(kIdleMeminfo, "max", "0", 0, 0);
    PoolPlan p = plan_pool(idle, agent_config(24));
    expect(p.ok, "the agent config fits");
    expect(p.kv_gib == 24, "KV as set");
    expect(p.advice_text.empty(), "no GPU share advice (there is no share to set)");
    p = plan_pool(idle, agent_config(0));
    expect(p.ok && p.kv_auto && p.kv_gib == kKvAutoMaxGiB, "auto KV takes the maximum of a 123 GiB pool");
    expect(p.snapshots == kSnapAutoLarge, "auto snapshots: 64");

    std::printf("plan with the pool in the page cache\n");
    const SystemMemory cached = gpu::linux_system_memory(kCachedMeminfo, "max", "0", 0, 0);
    p = plan_pool(cached, agent_config(24));
    expect(!p.ok, "refused: the GPU cannot take the page cache's memory");
    expect(has(p.error, "not enough GPU memory"), "the GPU refusal");
    expect(has(p.error, "drop_caches"), "says how to free the page cache");
    expect(!has(p.error, "NVIDIA app"), "no NVIDIA app advice");

    std::printf("plan: GPU block and pinned memory share the pool\n");
    // MemFree 60 GiB (the block fits it alone), MemAvailable 70 GiB (the pinned memory fits it alone), together not
    const std::string tight = "MemTotal: 129167404 kB\nMemFree: 62914560 kB\nMemAvailable: 73400320 kB\n";
    const SystemMemory t = gpu::linux_system_memory(tight, "max", "0", 0, 0);
    p = plan_pool(t, agent_config(24));
    expect(!p.ok, "refused: block + pinned over the available memory");
    expect(has(p.error, "unified"), "the unified-memory refusal");
    expect(!has(p.error, "NVIDIA app"), "no NVIDIA app advice");
    PoolAsk small = agent_config(4);
    small.snapshots = 8;
    p = plan_pool(t, small);
    expect(p.ok, "a smaller pool fits the same machine");

    std::printf("the made-up Windows machines are not unified\n");
    SystemMemory w;
    w.share = static_cast<uint64_t>(64 * kGiB), w.ram_total = static_cast<uint64_t>(62 * kGiB);
    w.ram_free = static_cast<uint64_t>(30 * kGiB);
    expect(!w.unified, "SystemMemory{} is not unified");
    p = plan_pool(w, agent_config(4));
    expect(p.ok, "64 GiB share and 30 GiB free RAM: separate pools, fits");
}

std::string slurp(const char* path) {
    std::ifstream f(path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

void test_this_machine() {
    std::printf("this machine's /proc/meminfo\n");
    const SystemMemory m = gpu::linux_system_memory(slurp("/proc/meminfo"), slurp("/sys/fs/cgroup/memory.max"),
                                                    slurp("/sys/fs/cgroup/memory.current"), 0, 0);
    std::printf("  pool %.2f GiB (%.2f used), RAM %.2f GiB (%.2f free)\n", m.share / kGiB, m.share_used / kGiB,
                m.ram_total / kGiB, m.ram_free / kGiB);
    expect(m.share > 1 * kGiB && m.share < 4096 * kGiB, "a plausible pool");
    expect(m.share_used < m.share, "used below the pool");
    expect(m.ram_total > 0 && m.ram_total <= m.share, "RAM at most the pool");
    expect(m.ram_free > 0 && m.ram_free <= m.ram_total, "free RAM within the RAM");
}

}  // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    test_parse();
    test_plan();
    test_this_machine();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("engine_system_memory_linux_tests: %lld checks, %lld failed (%.2f s)\n", g_checks, g_fails, s);
    return g_fails == 0 ? 0 : 1;
}
