// counters.cpp - Windows' GPU memory counters for this process and for the adapter. CUDA cannot say whether a
// cudaMalloc block lies in the share or in borrowed Windows RAM; these counters can (lab/memory 1, S15 2.2). Also the
// machine's memory as the start's plan needs it (system_memory: DXGI, the counters, the RAM), without CUDA.
#ifdef _WIN32
#include <windows.h>
#include <dxgi.h>
#include <pdh.h>
#include <pdhmsg.h>
#endif

#include <cwchar>
#include <format>
#include <vector>

#include "src/gpu/gpu.h"
#ifndef _WIN32
#include <cstdio>
#include <string>

#include "src/gpu/system_memory_linux.h"
#endif

namespace fp4::gpu {
#ifdef _WIN32

namespace {

// Sums the values of all instances of `path` (a wildcard counter path) whose name starts with `prefix` and
// contains the adapter's LUID.
Result<uint64_t> sum_counter(const wchar_t* path, const std::wstring& prefix, uint32_t luid_low, int32_t luid_high) {
    PDH_HQUERY query = nullptr;
    if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS) return fail("PdhOpenQuery failed");
    PDH_HCOUNTER counter = nullptr;
    PDH_STATUS s = PdhAddEnglishCounterW(query, path, 0, &counter);
    if (s == ERROR_SUCCESS) s = PdhCollectQueryData(query);
    if (s != ERROR_SUCCESS) {
        PdhCloseQuery(query);
        return fail("PDH counter query failed (0x{:08x})", static_cast<uint32_t>(s));
    }
    DWORD size = 0, count = 0;
    PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE | PDH_FMT_NOCAP100, &size, &count, nullptr);
    std::vector<unsigned char> buffer(size + 64);
    auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buffer.data());
    s = PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE | PDH_FMT_NOCAP100, &size, &count, items);
    PdhCloseQuery(query);
    // No instance at all (a process that has not touched the GPU yet) reads as zero.
    if (s == static_cast<PDH_STATUS>(PDH_CSTATUS_NO_INSTANCE) || s == static_cast<PDH_STATUS>(PDH_NO_DATA)) return 0;
    if (s != ERROR_SUCCESS) return fail("PdhGetFormattedCounterArray failed (0x{:08x})", static_cast<uint32_t>(s));
    wchar_t luid[64];
    std::swprintf(luid, 64, L"luid_0x%08X_0x%08X", static_cast<unsigned>(luid_high), luid_low);
    uint64_t sum = 0;
    for (DWORD i = 0; i < count; ++i) {
        std::wstring_view name(items[i].szName);
        if (!name.starts_with(prefix) || name.find(luid) == std::wstring_view::npos) continue;
        sum += static_cast<uint64_t>(items[i].FmtValue.largeValue);
    }
    return sum;
}

}  // namespace

Result<MemoryCounters> process_memory() {
    wchar_t dedicated[128], shared[128];
    const unsigned long pid = GetCurrentProcessId();
    std::swprintf(dedicated, 128, L"\\GPU Process Memory(pid_%lu_*)\\Dedicated Usage", pid);
    std::swprintf(shared, 128, L"\\GPU Process Memory(pid_%lu_*)\\Shared Usage", pid);
    const std::wstring prefix = std::format(L"pid_{}_", pid);
    const DeviceInfo& dev = device();
    auto d = sum_counter(dedicated, prefix, dev.luid_low, dev.luid_high);
    if (!d) return std::unexpected(d.error());
    auto s = sum_counter(shared, prefix, dev.luid_low, dev.luid_high);
    if (!s) return std::unexpected(s.error());
    return MemoryCounters{*d, *s};
}

Result<uint64_t> adapter_dedicated_used() {
    const DeviceInfo& dev = device();
    return sum_counter(L"\\GPU Adapter Memory(*)\\Dedicated Usage", L"luid_", dev.luid_low, dev.luid_high);
}

Result<SystemMemory> system_memory() {
    SystemMemory m;
    // The adapter: CUDA's after start(), else (no context: Core::plan) the NVIDIA adapter with the largest share
    const DeviceInfo& dev = device();
    const bool by_luid = dev.share_bytes != 0;
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))))
        return fail("CreateDXGIFactory1 failed");
    bool found = false;
    uint32_t luid_low = 0;
    int32_t luid_high = 0;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc))) {
            const bool match = by_luid ? desc.AdapterLuid.LowPart == dev.luid_low && desc.AdapterLuid.HighPart == dev.luid_high
                                       : desc.VendorId == 0x10de && desc.DedicatedVideoMemory > m.share;
            if (match) {
                m.share = desc.DedicatedVideoMemory;
                m.shared_segment = desc.SharedSystemMemory;
                luid_low = desc.AdapterLuid.LowPart, luid_high = desc.AdapterLuid.HighPart;
                found = true;
            }
        }
        adapter->Release();
    }
    factory->Release();
    if (!found) return fail("no NVIDIA GPU was found (DXGI lists none): this build runs only on the NVIDIA N1X");
    auto ded = sum_counter(L"\\GPU Adapter Memory(*)\\Dedicated Usage", L"luid_", luid_low, luid_high);
    if (!ded) return std::unexpected(ded.error());
    auto sh = sum_counter(L"\\GPU Adapter Memory(*)\\Shared Usage", L"luid_", luid_low, luid_high);
    if (!sh) return std::unexpected(sh.error());
    m.share_used = *ded, m.shared_used = *sh;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) m.ram_total = ms.ullTotalPhys, m.ram_free = ms.ullAvailPhys;
    ULONGLONG kib = 0;
    if (GetPhysicallyInstalledSystemMemory(&kib)) m.ram_installed = static_cast<uint64_t>(kib) * 1024;
    return m;
}

#else

// Linux (GB10): no per-process dedicated/shared counters and no carve-out. "Dedicated" is what CUDA reports in use
// of the unified pool (all processes, device and pinned host memory alike); "shared" is not told apart (0).
Result<MemoryCounters> process_memory() {
    size_t free = 0, total = 0;
    FP4_CUDA(cudaMemGetInfo(&free, &total));
    return MemoryCounters{static_cast<uint64_t>(total - free), 0};
}

Result<uint64_t> adapter_dedicated_used() {
    size_t free = 0, total = 0;
    FP4_CUDA(cudaMemGetInfo(&free, &total));
    return static_cast<uint64_t>(total - free);
}

namespace {
std::string read_text(const char* path) {
    std::string s;
    if (std::FILE* f = std::fopen(path, "r")) {
        char buf[4096];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) s.append(buf, n);
        std::fclose(f);
    }
    return s;
}
}  // namespace

// Linux: /proc/meminfo, the container's cgroup v2 limit, and CUDA's pool once start() has opened a context (Core::plan
// opens none); what each number means on GB10: src/gpu/system_memory_linux.h.
Result<SystemMemory> system_memory() {
    size_t free = 0, total = 0;
    if (device().share_bytes != 0) FP4_CUDA(cudaMemGetInfo(&free, &total));
    const std::string meminfo = read_text("/proc/meminfo");
    if (meminfo.empty() && total == 0) return fail("/proc/meminfo could not be read");
    return linux_system_memory(meminfo, read_text("/sys/fs/cgroup/memory.max"),
                               read_text("/sys/fs/cgroup/memory.current"), total, free);
}

#endif
}  // namespace fp4::gpu
