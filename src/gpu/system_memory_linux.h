// system_memory_linux.h - Linux only (GB10 / DGX Spark): the machine's numbers for the start's memory plan
// (src/engine/memplan.h) from the texts of /proc/meminfo and the container's cgroup files, and CUDA's pool where a
// context is open. gpu::system_memory() (counters.cpp) reads the files and calls it; its tests pass made-up texts.
// No CUDA and no system headers here.
//
// GB10 has no carve-out: the GPU allocates from the same unified memory as everything else. Measured 2026-12-19 on a
// DGX Spark (driver 620.73.04, CUDA 13.5): cudaMemGetInfo's total is MemTotal and its free is MemFree, to the KiB; the page
// cache counts as used there (cudaMalloc does not reclaim it), while the kernel hands it to ordinary and pinned
// allocations (MemAvailable). So:
//   share        the pool: cudaMemGetInfo total with a context, else MemTotal (the same number)
//   share_used   pool less what CUDA can allocate: total - cudaMemGetInfo free, else MemTotal - MemFree
//   ram_total    MemTotal, at most the cgroup's memory.max
//   ram_free     MemAvailable (what can be pinned), at most memory.max - memory.current
//   ram_installed MemTotal (the pool is all of the memory: nothing to add for a share)
//   shared_segment, shared_used  0: no such limit
//   unified      true: the plan counts the GPU block and the pinned memory against one pool (memplan.cpp)
#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string_view>

#include "src/gpu/system_memory.h"

namespace fp4::gpu {

namespace detail {

inline std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\n' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

// The value of "<key>: <n> kB" in /proc/meminfo, in bytes; false when the key is missing.
inline bool meminfo_bytes(std::string_view text, std::string_view key, uint64_t* out) {
    while (!text.empty()) {
        const size_t eol = text.find('\n');
        std::string_view line = text.substr(0, eol);
        text = eol == std::string_view::npos ? std::string_view() : text.substr(eol + 1);
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos || line.substr(0, colon) != key) continue;
        std::string_view v = trim(line.substr(colon + 1));
        uint64_t n = 0;
        const auto r = std::from_chars(v.data(), v.data() + v.size(), n);
        if (r.ec != std::errc()) return false;
        v = trim(std::string_view(r.ptr, static_cast<size_t>(v.data() + v.size() - r.ptr)));
        *out = v == "kB" ? n * 1024 : n;
        return true;
    }
    return false;
}

// A cgroup v2 byte count (memory.max, memory.current); false for "max", an empty text or junk.
inline bool cgroup_bytes(std::string_view text, uint64_t* out) {
    text = trim(text);
    if (text.empty() || text == "max") return false;
    uint64_t n = 0;
    const auto r = std::from_chars(text.data(), text.data() + text.size(), n);
    if (r.ec != std::errc() || r.ptr != text.data() + text.size()) return false;
    *out = n;
    return true;
}

}  // namespace detail

// cuda_total 0: no CUDA context (Core::plan), the pool from /proc/meminfo.
inline SystemMemory linux_system_memory(std::string_view meminfo, std::string_view cgroup_max,
                                        std::string_view cgroup_current, uint64_t cuda_total, uint64_t cuda_free) {
    SystemMemory m;
    m.unified = true;
    uint64_t total = 0, mfree = 0, avail = 0;
    const bool have_total = detail::meminfo_bytes(meminfo, "MemTotal", &total);
    const bool have_free = detail::meminfo_bytes(meminfo, "MemFree", &mfree);
    const bool have_avail = detail::meminfo_bytes(meminfo, "MemAvailable", &avail);
    if (cuda_total > 0) {
        m.share = cuda_total;
        m.share_used = cuda_total > cuda_free ? cuda_total - cuda_free : 0;
    } else if (have_total) {
        m.share = total;
        m.share_used = have_free && total > mfree ? total - mfree : 0;
    }
    if (have_total) m.ram_total = m.ram_installed = total;
    if (have_avail) m.ram_free = std::min(avail, m.ram_total > 0 ? m.ram_total : avail);
    uint64_t limit = 0, current = 0;
    if (detail::cgroup_bytes(cgroup_max, &limit) && (m.ram_total == 0 || limit < m.ram_total)) {
        m.ram_total = limit;
        const uint64_t left = detail::cgroup_bytes(cgroup_current, &current) && current < limit ? limit - current : 1;
        // over the limit: 1 byte (0 would read as "unknown" and switch the test off)
        m.ram_free = m.ram_free > 0 ? std::max<uint64_t>(1, std::min(m.ram_free, left)) : left;
    }
    return m;
}

}  // namespace fp4::gpu
