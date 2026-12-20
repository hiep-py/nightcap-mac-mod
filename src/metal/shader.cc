// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nightcap/metal/shader.h"

#include "hd530_mods.h"
#include "nightcap/perf/trace.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <utility>
#include <vector>

namespace nightcap::metal {
namespace {

constexpr std::uint32_t kSpirvCacheMagic = 0x4E535056U;  // 'NSPV'
constexpr std::uint32_t kSpirvCacheVersion = 1U;

bool FastMathEnabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("NIGHTCAP_MOD_FASTMATH");
        if (v == nullptr) return false;
        const std::string_view sv(v);
        return sv == "1" || sv == "true" || sv == "on";
    }();
    return enabled;
}

std::filesystem::path SpirvCacheDir() {
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] == '/') {
        return std::filesystem::path(xdg) / "nightcap" / "spirv-cache";
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] == '/') {
        return std::filesystem::path(home) / ".cache" / "nightcap" / "spirv-cache";
    }
    return {};
}

std::uint64_t CacheKey(std::uint64_t bitcode_hash, std::string_view name) {
    std::uint64_t hash = bitcode_hash ^ (FastMathEnabled() ? 0x9e3779b97f4a7c15ULL : 0ULL);
    for (const char c : name) {
        hash = (hash ^ static_cast<std::uint8_t>(c)) * 0x100000001b3ULL;
    }
    return hash;
}

struct Writer {
    std::vector<std::byte> bytes;
    template <class T>
    void Pod(const T& v) {
        const auto* p = reinterpret_cast<const std::byte*>(&v);
        bytes.insert(bytes.end(), p, p + sizeof(T));
    }
    void Str(const std::string& s) {
        const std::uint32_t n = static_cast<std::uint32_t>(s.size());
        Pod(n);
        if (n > 0) {
            const auto* p = reinterpret_cast<const std::byte*>(s.data());
            bytes.insert(bytes.end(), p, p + n);
        }
    }
};

struct Reader {
    const std::byte* data = nullptr;
    std::size_t size = 0;
    std::size_t at = 0;
    bool ok = true;
    template <class T>
    void Pod(T& v) {
        if (!ok || at + sizeof(T) > size) {
            ok = false;
            return;
        }
        std::memcpy(&v, data + at, sizeof(T));
        at += sizeof(T);
    }
    void Str(std::string& s) {
        std::uint32_t n = 0;
        Pod(n);
        if (!ok || n > 4096 || at + n > size) {
            ok = false;
            return;
        }
        s.assign(reinterpret_cast<const char*>(data + at), n);
        at += n;
    }
};

bool LoadCachedSpirv(const std::filesystem::path& file, std::vector<std::uint32_t>& spirv, air::EntryPoint& entry) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto len = in.tellg();
    if (len < 16 || len > 16 * 1024 * 1024) return false;
    std::vector<std::byte> buf(static_cast<std::size_t>(len));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(buf.data()), len)) return false;

    Reader r{buf.data(), buf.size(), 0, true};
    std::uint32_t magic = 0, version = 0, word_count = 0;
    r.Pod(magic);
    r.Pod(version);
    r.Pod(word_count);
    if (!r.ok || magic != kSpirvCacheMagic || version != kSpirvCacheVersion || word_count == 0 ||
        word_count > 4 * 1024 * 1024 || r.at + static_cast<std::size_t>(word_count) * sizeof(std::uint32_t) > r.size) {
        return false;
    }
    spirv.resize(word_count);
    std::memcpy(spirv.data(), r.data + r.at, static_cast<std::size_t>(word_count) * sizeof(std::uint32_t));
    r.at += static_cast<std::size_t>(word_count) * sizeof(std::uint32_t);

    std::uint8_t stage = 0;
    std::uint32_t arg_count = 0, out_count = 0;
    r.Pod(stage);
    r.Str(entry.name);
    r.Pod(arg_count);
    if (!r.ok || stage > 2 || arg_count > 1024) return false;
    entry.stage = static_cast<air::Stage>(stage);
    entry.arguments.resize(arg_count);
    for (air::Argument& a : entry.arguments) {
        std::uint8_t kind = 0, interp = 0, access = 0, shape = 0, texel = 0;
        r.Pod(kind);
        r.Pod(a.index);
        r.Pod(interp);
        r.Pod(access);
        r.Pod(shape);
        r.Pod(texel);
        r.Pod(a.buffer_size);
        r.Str(a.type_name);
        r.Str(a.name);
        a.kind = static_cast<air::Argument::Kind>(kind);
        a.interpolation = static_cast<air::Interpolation>(interp);
        a.access = static_cast<air::Access>(access);
        a.shape = static_cast<air::TextureShape>(shape);
        a.texel = static_cast<air::Scalar>(texel);
    }
    r.Pod(out_count);
    if (!r.ok || out_count > 256) return false;
    entry.outputs.resize(out_count);
    for (air::Output& o : entry.outputs) {
        std::uint8_t kind = 0;
        r.Pod(kind);
        r.Pod(o.index);
        r.Str(o.type_name);
        r.Str(o.name);
        o.kind = static_cast<air::Output::Kind>(kind);
    }
    return r.ok && r.at == r.size;
}

void SaveCachedSpirv(const std::filesystem::path& file, const std::vector<std::uint32_t>& spirv,
                     const air::EntryPoint& entry) {
    Writer w;
    w.Pod(kSpirvCacheMagic);
    w.Pod(kSpirvCacheVersion);
    const std::uint32_t word_count = static_cast<std::uint32_t>(spirv.size());
    w.Pod(word_count);
    const auto* spv_bytes = reinterpret_cast<const std::byte*>(spirv.data());
    w.bytes.insert(w.bytes.end(), spv_bytes, spv_bytes + spirv.size() * sizeof(std::uint32_t));

    const std::uint8_t stage = static_cast<std::uint8_t>(entry.stage);
    w.Pod(stage);
    w.Str(entry.name);
    const std::uint32_t arg_count = static_cast<std::uint32_t>(entry.arguments.size());
    w.Pod(arg_count);
    for (const air::Argument& a : entry.arguments) {
        const std::uint8_t kind = static_cast<std::uint8_t>(a.kind);
        const std::uint8_t interp = static_cast<std::uint8_t>(a.interpolation);
        const std::uint8_t access = static_cast<std::uint8_t>(a.access);
        const std::uint8_t shape = static_cast<std::uint8_t>(a.shape);
        const std::uint8_t texel = static_cast<std::uint8_t>(a.texel);
        w.Pod(kind);
        w.Pod(a.index);
        w.Pod(interp);
        w.Pod(access);
        w.Pod(shape);
        w.Pod(texel);
        w.Pod(a.buffer_size);
        w.Str(a.type_name);
        w.Str(a.name);
    }
    const std::uint32_t out_count = static_cast<std::uint32_t>(entry.outputs.size());
    w.Pod(out_count);
    for (const air::Output& o : entry.outputs) {
        const std::uint8_t kind = static_cast<std::uint8_t>(o.kind);
        w.Pod(kind);
        w.Pod(o.index);
        w.Str(o.type_name);
        w.Str(o.name);
    }

    std::error_code ec;
    std::filesystem::create_directories(file.parent_path(), ec);
    const std::filesystem::path tmp = file.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return;
        out.write(reinterpret_cast<const char*>(w.bytes.data()), static_cast<std::streamsize>(w.bytes.size()));
    }
    std::filesystem::rename(tmp, file, ec);
}

}  // namespace

Function::~Function() {
    if (compiled_ && *compiled_ && (*compiled_)->module != VK_NULL_HANDLE) {
        vkDestroyShaderModule(device_->vulkan().device(), (*compiled_)->module, nullptr);
    }
}

Result<const Function::Compiled*> Function::Compile() {
    const std::lock_guard guard(lock_);
    if (!compiled_) {
        const perf::TraceScope zone(perf::ActiveProfileTrace(), "translate shader", "pipeline");
        const auto started = std::chrono::steady_clock::now();
        compiled_ = [&]() -> Result<Compiled> {
            std::filesystem::path cache_file;
            const bool use_cache = GetHd530Mods().spirv_cache;
            if (use_cache) {
                static std::atomic<bool> told{false};
                if (const std::filesystem::path dir = SpirvCacheDir(); !dir.empty()) {
                    if (!told.exchange(true)) {
                        std::fprintf(stderr, "[nightcap-mod] SPIR-V disk cache enabled (%s)\n", dir.c_str());
                    }
                    char name_buf[32];
                    std::snprintf(name_buf, sizeof name_buf, "v1_%016llx.bin",
                                  static_cast<unsigned long long>(CacheKey(Fingerprint(), source_.name)));
                    cache_file = dir / name_buf;
                    std::vector<std::uint32_t> cached_spirv;
                    air::EntryPoint cached_entry;
                    if (LoadCachedSpirv(cache_file, cached_spirv, cached_entry)) {
                        Compiled compiled;
                        VkShaderModuleCreateInfo info{};
                        info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                        info.codeSize = cached_spirv.size() * sizeof(std::uint32_t);
                        info.pCode = cached_spirv.data();
                        if (vkCreateShaderModule(device_->vulkan().device(), &info, nullptr, &compiled.module) ==
                            VK_SUCCESS) {
                            compiled.entry = std::move(cached_entry);
                            return compiled;
                        }
                    }
                }
            }
            NIGHTCAP_TRY(shader, air::Translate(source_.bitcode, source_.name));
            if (!cache_file.empty()) SaveCachedSpirv(cache_file, shader.spirv, shader.entry);
            Compiled compiled;
            VkShaderModuleCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            info.codeSize = shader.spirv.size() * sizeof(std::uint32_t);
            info.pCode = shader.spirv.data();
            const VkResult result = vkCreateShaderModule(device_->vulkan().device(), &info, nullptr, &compiled.module);
            if (result != VK_SUCCESS)
                return fail("Vulkan refused shader " + source_.name + ": " + std::to_string(result));
            compiled.entry = std::move(shader.entry);
            return compiled;
        }();
        const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - started;
        if (took.count() > 10.0) {
            std::fprintf(stderr, "  [metal] shader %s translated in %.1f ms\n", source_.name.c_str(), took.count());
        }
    }
    if (!*compiled_) return std::unexpected(compiled_->error());
    return &**compiled_;
}

Result<std::shared_ptr<Library>> Library::Create(std::shared_ptr<Device> device, std::span<const std::byte> data) {
    const perf::TraceScope zone(perf::ActiveProfileTrace(), "read metallib", "pipeline");
    // The functions' bitcode points into this copy.
    const auto kept = std::make_shared<const std::vector<std::byte>>(data.begin(), data.end());
    NIGHTCAP_TRY(sources, air::ReadMetallib(*kept));
    std::shared_ptr<Library> library(new Library());
    for (air::LibraryFunction& source : sources) {
        std::shared_ptr<Function> function(new Function());
        function->device_ = device;
        function->data_ = kept;
        function->source_ = std::move(source);
        library->functions_.push_back(std::move(function));
    }
    return library;
}

std::uint64_t BitcodeFingerprint(std::span<const std::byte> bitcode) {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (const std::byte byte : bitcode) hash = (hash ^ static_cast<std::uint8_t>(byte)) * 0x100000001b3ULL;
    return hash;
}

std::uint64_t Function::Fingerprint() const { return BitcodeFingerprint(source_.bitcode); }

std::shared_ptr<Function> Library::Find(std::string_view name) const {
    for (const std::shared_ptr<Function>& function : functions_) {
        if (function->name() == name) return function;
    }
    return nullptr;
}

}
