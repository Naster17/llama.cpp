#include "ggml-xdna.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "../ggml-quants.h"

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#if __has_include(<xrt/xrt_system.h>)
#include <xrt/xrt_system.h>
#else
#include <xrt/experimental/xrt_system.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <map>
#include <tuple>
#include <dlfcn.h>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif


static ggml_guid_t ggml_backend_xdna_guid(void) {
    static ggml_guid guid = { 0x3a, 0x7c, 0x11, 0xd4, 0x9e, 0x52, 0x4b, 0x80,
                              0xa6, 0x1f, 0x2d, 0x83, 0xc9, 0x4e, 0x70, 0xb5 };
    return &guid;
}
struct ggml_backend_xdna_device_context {
    std::string name;
    std::string description;
    std::string device_id;
    ggml_backend_buffer_type buft = {};
};

struct ggml_backend_xdna_context {
    int device;
    std::string name;
};

static std::vector<ggml_backend_xdna_device_context *> ggml_xdna_enumerate_devices() {
    std::vector<ggml_backend_xdna_device_context *> devices;
    try {
        const unsigned int count = xrt::system::enumerate_devices();
        for (unsigned int i = 0; i < count; ++i) {
            try {
                xrt::device dev(i);
                std::string bdf;
                std::string dev_name;
                try {
                    bdf = dev.get_info<xrt::info::device::bdf>();
                } catch (...) {
                    bdf.clear();
                }
                try {
                    dev_name = dev.get_info<xrt::info::device::name>();
                } catch (...) {
                    dev_name.clear();
                }

                // keep AMD XDNA/NPU devices; accept unknown names to avoid false negatives
                const bool is_xdna = dev_name.find("RyzenAI") != std::string::npos ||
                                     dev_name.find("NPU") != std::string::npos ||
                                     dev_name.find("IPU") != std::string::npos ||
                                     dev_name.find("xdna") != std::string::npos ||
                                     dev_name.find("XDNA") != std::string::npos;
                if (!dev_name.empty() && !is_xdna) {
                    continue;
                }

                auto * ctx = new ggml_backend_xdna_device_context;
                ctx->name        = bdf.empty() ? "XDNA" + std::to_string(i) : "XDNA:" + bdf;
                ctx->description = dev_name.empty() ? "AMD XDNA NPU" : dev_name;
                if (!bdf.empty()) {
                    ctx->description += " (" + bdf + ")";
                }
                ctx->device_id = bdf;
                devices.push_back(ctx);
            } catch (const std::exception & e) {
                GGML_LOG_DEBUG("%s: skipping XRT device %u: %s\n", __func__, i, e.what());
            }
        }
    } catch (const std::exception & e) {
        GGML_LOG_DEBUG("%s: XRT device enumeration failed: %s\n", __func__, e.what());
    } catch (...) {
        GGML_LOG_DEBUG("%s: XRT device enumeration failed\n", __func__);
    }
    return devices;
}

static const std::vector<ggml_backend_xdna_device_context *> & ggml_xdna_get_devices() {
    static const std::vector<ggml_backend_xdna_device_context *> devices = ggml_xdna_enumerate_devices();
    return devices;
}

//
// BF16 tiled matmul runtime (PoC)
//

static constexpr int XDNA_MM_TILE = 512;

struct ggml_xdna_bf16_matmul {
    bool loaded = false;
    bool failed = false;
    std::string xclbin_path;
    std::string insts_path;
    std::unique_ptr<xrt::device> device;
    std::unique_ptr<xrt::hw_context> context;
    std::unique_ptr<xrt::kernel> kernel;
    std::unique_ptr<xrt::bo> bo_instr;
    std::unique_ptr<xrt::bo> bo_a;
    std::unique_ptr<xrt::bo> bo_b;
    std::unique_ptr<xrt::bo> bo_c;
    std::vector<uint32_t> instr;
    struct cache_entry { std::vector<uint16_t> data; ggml_type type; int64_t K; int64_t M; };
    std::unordered_map<const void *, cache_entry> weight_cache;
    size_t weight_cache_bytes = 0;
    std::mutex mutex;
};

static ggml_xdna_bf16_matmul & ggml_xdna_bf16_matmul_get() {
    static ggml_xdna_bf16_matmul rt;
    return rt;
}

struct ggml_xdna_whole_matmul {
    bool loaded = false;
    bool failed = false;
    void * dispatch_lib = nullptr;
    using dispatch_fn_t = int64_t (*)(int32_t, int32_t, int32_t, uint32_t **);
    dispatch_fn_t dispatch = nullptr;
    std::unique_ptr<xrt::device> device;
    std::unique_ptr<xrt::hw_context> context;
    std::unique_ptr<xrt::kernel> kernel;
    std::unique_ptr<xrt::bo> bo_instr;
    std::unique_ptr<xrt::bo> bo_a;
    std::unique_ptr<xrt::bo> bo_b;
    std::unique_ptr<xrt::bo> bo_c;
    uint16_t * a_map = nullptr;
    uint16_t * b_map = nullptr;
    uint16_t * c_map = nullptr;
    void * instr_map = nullptr;
    std::unique_ptr<xrt::run> run;
    size_t max_a = 0, max_b = 0, max_c = 0;
    size_t max_instr = 0;
    int64_t max_k_chunk = 2048;
    struct inst_cache_entry { std::vector<uint32_t> words; };
    std::map<std::tuple<int64_t,int64_t,int64_t>, inst_cache_entry> inst_cache;
    std::tuple<int64_t,int64_t,int64_t> last_inst_key = {-1,-1,-1};
    size_t last_ninst = 0;
    std::vector<float> acc_buf;
    struct a_bo_cache_entry { std::unique_ptr<xrt::bo> bo; uint16_t * map = nullptr; size_t bytes = 0; };
    std::map<std::tuple<const void*,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t>, a_bo_cache_entry> a_bo_cache;
    size_t a_bo_cache_bytes = 0;
    struct b_bo_cache_entry { std::unique_ptr<xrt::bo> bo; uint16_t * map = nullptr; size_t bytes = 0; };
    std::map<std::tuple<const void*,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t>, b_bo_cache_entry> b_bo_cache;
    size_t b_bo_cache_bytes = 0;
    std::mutex mutex;
};

static ggml_xdna_whole_matmul & ggml_xdna_whole_get() {
    static ggml_xdna_whole_matmul rt;
    return rt;
}
static ggml_xdna_whole_matmul & ggml_xdna_whole_n32_get() {
    static ggml_xdna_whole_matmul rt;
    return rt;
}
static ggml_xdna_whole_matmul & ggml_xdna_whole_n64_get() {
    static ggml_xdna_whole_matmul rt;
    return rt;
}
static ggml_xdna_whole_matmul & ggml_xdna_whole_n16_get() {
    static ggml_xdna_whole_matmul rt;
    return rt;
}

static bool ggml_xdna_whole_init(ggml_xdna_whole_matmul & rt, const char * xclbin_env_name, const char * dispatch_env_name) {
    if (rt.loaded || rt.failed) return rt.loaded;
    const char * xclbin_env = getenv(xclbin_env_name);
    const char * dispatch_env = getenv(dispatch_env_name);
    if (!xclbin_env || !dispatch_env) { rt.failed = true; return false; }
    try {
        rt.dispatch_lib = dlopen(dispatch_env, RTLD_LAZY);
        if (!rt.dispatch_lib) { GGML_LOG_ERROR("%s: dlopen %s: %s\n", __func__, dispatch_env, dlerror()); rt.failed = true; return false; }
        rt.dispatch = (ggml_xdna_whole_matmul::dispatch_fn_t) dlsym(rt.dispatch_lib, "dispatch_generate");
        if (!rt.dispatch) { GGML_LOG_ERROR("%s: missing dispatch_generate in %s\n", __func__, dispatch_env); rt.failed = true; return false; }
        rt.device = std::make_unique<xrt::device>(0);
        auto xclbin = xrt::xclbin(std::string(xclbin_env));
        auto xkernels = xclbin.get_kernels();
        auto xkernel = *std::find_if(xkernels.begin(), xkernels.end(), [](xrt::xclbin::kernel & k){ return k.get_name().rfind("MLIR_AIE",0)==0; });
        const std::string kernel_name = xkernel.get_name();
        rt.device->register_xclbin(xclbin);
        rt.context = std::make_unique<xrt::hw_context>(*rt.device, xclbin.get_uuid());
        rt.kernel = std::make_unique<xrt::kernel>(*rt.context, kernel_name);
        // allocate for max shapes (cover 128000x2048x128)
        rt.max_a = 128000ull * 2048 * sizeof(uint16_t);
        rt.max_b = 8192ull * 512 * sizeof(uint16_t);
        rt.max_c = 128000ull * 512 * sizeof(uint16_t);
        rt.max_instr = 256 * 1024;
        rt.bo_instr = std::make_unique<xrt::bo>(*rt.device, rt.max_instr, XCL_BO_FLAGS_CACHEABLE, rt.kernel->group_id(1));
        rt.bo_a = std::make_unique<xrt::bo>(*rt.device, rt.max_a, XRT_BO_FLAGS_HOST_ONLY, rt.kernel->group_id(3));
        rt.bo_b = std::make_unique<xrt::bo>(*rt.device, rt.max_b, XRT_BO_FLAGS_HOST_ONLY, rt.kernel->group_id(4));
        rt.bo_c = std::make_unique<xrt::bo>(*rt.device, rt.max_c, XRT_BO_FLAGS_HOST_ONLY, rt.kernel->group_id(5));
        rt.instr_map = rt.bo_instr->map<void*>();
        rt.a_map = rt.bo_a->map<uint16_t*>();
        rt.b_map = rt.bo_b->map<uint16_t*>();
        rt.c_map = rt.bo_c->map<uint16_t*>();
        rt.run = std::make_unique<xrt::run>(*rt.kernel);
        rt.loaded = true;
        GGML_LOG_INFO("%s: loaded XDNA whole matmul xclbin=%s dispatch=%s\n", __func__, xclbin_env, dispatch_env);
        return true;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("%s: %s\n", __func__, e.what());
        rt.failed = true;
        return false;
    }
}

static bool ggml_xdna_bf16_matmul_init(ggml_xdna_bf16_matmul & rt) {
    if (rt.loaded || rt.failed) {
        return rt.loaded;
    }

    const char * xclbin_env = getenv("GGML_XDNA_BF16_XCLBIN");
    const char * insts_env  = getenv("GGML_XDNA_BF16_INSTS");
    if (!xclbin_env || !insts_env) {
        rt.failed = true;
        GGML_LOG_DEBUG("%s: GGML_XDNA_BF16_XCLBIN/INSTS not set, bf16 matmul offload disabled\n", __func__);
        return false;
    }

    try {
        std::ifstream f(insts_env, std::ios::binary);
        if (!f) {
            GGML_LOG_ERROR("%s: failed to open insts: %s\n", __func__, insts_env);
            rt.failed = true;
            return false;
        }
        f.seekg(0, std::ios::end);
        const size_t insts_bytes = (size_t) f.tellg();
        f.seekg(0, std::ios::beg);
        rt.instr.resize(insts_bytes / sizeof(uint32_t));
        f.read(reinterpret_cast<char *>(rt.instr.data()), insts_bytes);

        rt.device = std::make_unique<xrt::device>(0);
        auto xclbin = xrt::xclbin(std::string(xclbin_env));
        auto xkernels = xclbin.get_kernels();
        auto xkernel = *std::find_if(xkernels.begin(), xkernels.end(), [](xrt::xclbin::kernel & k) {
            return k.get_name().rfind("MLIR_AIE", 0) == 0;
        });
        const std::string kernel_name = xkernel.get_name();
        rt.device->register_xclbin(xclbin);
        rt.context = std::make_unique<xrt::hw_context>(*rt.device, xclbin.get_uuid());
        rt.kernel = std::make_unique<xrt::kernel>(*rt.context, kernel_name);

        constexpr size_t bytes = XDNA_MM_TILE * XDNA_MM_TILE * sizeof(uint16_t);
        rt.bo_instr = std::make_unique<xrt::bo>(*rt.device, rt.instr.size() * sizeof(uint32_t), XCL_BO_FLAGS_CACHEABLE, rt.kernel->group_id(1));
        rt.bo_a     = std::make_unique<xrt::bo>(*rt.device, bytes, XRT_BO_FLAGS_HOST_ONLY, rt.kernel->group_id(3));
        rt.bo_b     = std::make_unique<xrt::bo>(*rt.device, bytes, XRT_BO_FLAGS_HOST_ONLY, rt.kernel->group_id(4));
        rt.bo_c     = std::make_unique<xrt::bo>(*rt.device, bytes, XRT_BO_FLAGS_HOST_ONLY, rt.kernel->group_id(5));
        std::memcpy(rt.bo_instr->map<void *>(), rt.instr.data(), rt.instr.size() * sizeof(uint32_t));
        rt.bo_instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);

        rt.xclbin_path = xclbin_env;
        rt.insts_path = insts_env;
        rt.loaded = true;
        GGML_LOG_INFO("%s: loaded XDNA bf16 matmul xclbin=%s\n", __func__, xclbin_env);
        return true;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("%s: failed to init XDNA bf16 matmul: %s\n", __func__, e.what());
        rt.failed = true;
        rt.loaded = false;
        return false;
    }
}

static inline uint16_t ggml_xdna_f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}

static inline float ggml_xdna_bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static bool ggml_xdna_can_mul_mat(const struct ggml_tensor * dst) {
    if (dst->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (!src0 || !src1) {
        return false;
    }
    if (src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_F16 &&
        src0->type != GGML_TYPE_F32  && src0->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (src1->type != GGML_TYPE_BF16 && src1->type != GGML_TYPE_F16 && src1->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->type != GGML_TYPE_BF16 && dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2]  != 1 || dst->ne[3]  != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t K = src0->ne[0];
    if (K != src1->ne[0] || K <= 0) {
        return false;
    }
    if (src0->ne[1] <= 0 || src1->ne[1] <= 0) {
        return false;
    }
    if (src1->ne[1] <= 1) {
        return false;
    }
    const char * xclbin = std::getenv("GGML_XDNA_BF16_XCLBIN");
    const char * insts  = std::getenv("GGML_XDNA_BF16_INSTS");
    if (xclbin && insts && xclbin[0] && insts[0]) return true;
    const char * wx[] = {"GGML_XDNA_WHOLE_XCLBIN","GGML_XDNA_WHOLE_N16_XCLBIN","GGML_XDNA_WHOLE_N32_XCLBIN","GGML_XDNA_WHOLE_N64_XCLBIN"};
    for (auto *e : wx) { const char *v = getenv(e); if (v && v[0]) return true; }
    return false;
}

static const uint16_t * ggml_xdna_get_bf16_src0(ggml_xdna_bf16_matmul & rt, const struct ggml_tensor * src0) {
    if (src0->type == GGML_TYPE_BF16) {
        return (const uint16_t *) src0->data;
    }
    auto it = rt.weight_cache.find(src0->data);
    if (it != rt.weight_cache.end()) {
        if (it->second.type == src0->type && it->second.K == src0->ne[0] && it->second.M == src0->ne[1]) {
            return it->second.data.data();
        }
        rt.weight_cache_bytes -= it->second.data.size() * sizeof(uint16_t);
        rt.weight_cache.erase(it);
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const size_t n = (size_t) K * M;
    const size_t bytes = n * sizeof(uint16_t);
    const size_t limit = 8ull * 1024 * 1024 * 1024;
    if (rt.weight_cache_bytes + bytes > limit) {
        return nullptr;
    }
    std::vector<uint16_t> buf(n);
    if (src0->type == GGML_TYPE_F16) {
        const ggml_fp16_t * s = (const ggml_fp16_t *) src0->data;
        for (size_t i = 0; i < n; ++i) buf[i] = ggml_xdna_f32_to_bf16(ggml_fp16_to_fp32(s[i]));
    } else if (src0->type == GGML_TYPE_F32) {
        const float * s = (const float *) src0->data;
        for (size_t i = 0; i < n; ++i) buf[i] = ggml_xdna_f32_to_bf16(s[i]);
    } else if (src0->type == GGML_TYPE_Q8_0) {
        std::vector<float> tmp(K);
        for (int64_t m = 0; m < M; ++m) {
            const block_q8_0 * blocks = (const block_q8_0 *) src0->data + m * (K / QK8_0);
            dequantize_row_q8_0(blocks, tmp.data(), K);
            for (int64_t k = 0; k < K; ++k) buf[m * K + k] = ggml_xdna_f32_to_bf16(tmp[k]);
        }
    } else {
        return nullptr;
    }
    rt.weight_cache_bytes += bytes;
    auto [ins, _] = rt.weight_cache.insert_or_assign(src0->data, ggml_xdna_bf16_matmul::cache_entry{std::move(buf), src0->type, K, M});
    GGML_LOG_INFO("%s: cached src0 %s [%lld,%lld] as bf16 (%zu MiB, total %zu MiB)\n",
        __func__, ggml_type_name(src0->type), (long long)K, (long long)M, bytes/(1024*1024), rt.weight_cache_bytes/(1024*1024));
    return ins->second.data.data();
}

static void ggml_xdna_load_a_tile(uint16_t * a, ggml_xdna_bf16_matmul & rt, const struct ggml_tensor * src0,
                                  int64_t m0, int64_t k0, int mt, int kt) {
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    std::memset(a, 0, XDNA_MM_TILE * XDNA_MM_TILE * sizeof(uint16_t));
    const uint16_t * cached = ggml_xdna_get_bf16_src0(rt, src0);
    for (int m = 0; m < mt; ++m) {
        const int64_t gm = m0 + m;
        if (gm >= M) break;
        if (cached) {
            const uint16_t * s = cached + gm * K + k0;
            for (int k = 0; k < kt; ++k) a[m * XDNA_MM_TILE + k] = s[k];
        } else if (src0->type == GGML_TYPE_Q8_0) {
            const int64_t row_off = gm * K + k0;
            const block_q8_0 * blocks = (const block_q8_0 *) src0->data + row_off / QK8_0;
            std::vector<float> tmp(kt);
            dequantize_row_q8_0(blocks, tmp.data(), kt);
            for (int k = 0; k < kt; ++k) a[m * XDNA_MM_TILE + k] = ggml_xdna_f32_to_bf16(tmp[k]);
        } else if (src0->type == GGML_TYPE_F16) {
            const ggml_fp16_t * s = (const ggml_fp16_t *) src0->data + gm * K + k0;
            for (int k = 0; k < kt; ++k) a[m * XDNA_MM_TILE + k] = ggml_xdna_f32_to_bf16(ggml_fp16_to_fp32(s[k]));
        } else if (src0->type == GGML_TYPE_F32) {
            const float * s = (const float *) src0->data + gm * K + k0;
            for (int k = 0; k < kt; ++k) a[m * XDNA_MM_TILE + k] = ggml_xdna_f32_to_bf16(s[k]);
        }
    }
}

static void ggml_xdna_load_b_tile(uint16_t * b, const struct ggml_tensor * src1,
                                  int64_t n0, int64_t k0, int nt, int kt) {
    const int64_t K = src1->ne[0];
    const int64_t N = src1->ne[1];
    std::memset(b, 0, XDNA_MM_TILE * XDNA_MM_TILE * sizeof(uint16_t));
    for (int n = 0; n < nt; ++n) {
        const int64_t gn = n0 + n;
        if (gn >= N) break;
        if (src1->type == GGML_TYPE_BF16) {
            const uint16_t * s = (const uint16_t *) src1->data + gn * K + k0;
            for (int k = 0; k < kt; ++k) b[k * XDNA_MM_TILE + n] = s[k];
        } else if (src1->type == GGML_TYPE_F16) {
            const ggml_fp16_t * s = (const ggml_fp16_t *) src1->data + gn * K + k0;
            for (int k = 0; k < kt; ++k) b[k * XDNA_MM_TILE + n] = ggml_xdna_f32_to_bf16(ggml_fp16_to_fp32(s[k]));
        } else if (src1->type == GGML_TYPE_F32) {
            const float * s = (const float *) src1->data + gn * K + k0;
            for (int k = 0; k < kt; ++k) b[k * XDNA_MM_TILE + n] = ggml_xdna_f32_to_bf16(s[k]);
        }
    }
}

static ggml_xdna_whole_matmul * ggml_xdna_whole_select(const struct ggml_tensor * src0, const struct ggml_tensor * src1, const struct ggml_tensor * dst) {
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) { return nullptr; }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) { return nullptr; }
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    if (M <= 0 || K <= 0 || N <= 0) { return nullptr; }
    if (src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_Q8_0) { return nullptr; }
    if (src1->type != GGML_TYPE_BF16 && src1->type != GGML_TYPE_F16 && src1->type != GGML_TYPE_F32) { return nullptr; }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16) { return nullptr; }
    if (K > 8192) { return nullptr; }
    if (N <= 16) { auto & rt = ggml_xdna_whole_n16_get(); if (ggml_xdna_whole_init(rt, "GGML_XDNA_WHOLE_N16_XCLBIN", "GGML_XDNA_WHOLE_N16_DISPATCH")) return &rt; }
    if (N <= 32) { auto & rt = ggml_xdna_whole_n32_get(); if (ggml_xdna_whole_init(rt, "GGML_XDNA_WHOLE_N32_XCLBIN", "GGML_XDNA_WHOLE_N32_DISPATCH")) return &rt; }
    if (N <= 64) { auto & rt = ggml_xdna_whole_n64_get(); if (ggml_xdna_whole_init(rt, "GGML_XDNA_WHOLE_N64_XCLBIN", "GGML_XDNA_WHOLE_N64_DISPATCH")) return &rt; }
    { auto & rt = ggml_xdna_whole_get(); if (ggml_xdna_whole_init(rt, "GGML_XDNA_WHOLE_XCLBIN", "GGML_XDNA_WHOLE_DISPATCH")) return &rt; }
    { auto & rt = ggml_xdna_whole_n64_get(); if (ggml_xdna_whole_init(rt, "GGML_XDNA_WHOLE_N64_XCLBIN", "GGML_XDNA_WHOLE_N64_DISPATCH")) return &rt; }
    { auto & rt = ggml_xdna_whole_n32_get(); if (ggml_xdna_whole_init(rt, "GGML_XDNA_WHOLE_N32_XCLBIN", "GGML_XDNA_WHOLE_N32_DISPATCH")) return &rt; }
    { auto & rt = ggml_xdna_whole_n16_get(); if (ggml_xdna_whole_init(rt, "GGML_XDNA_WHOLE_N16_XCLBIN", "GGML_XDNA_WHOLE_N16_DISPATCH")) return &rt; }
    return nullptr;
}

static bool ggml_xdna_whole_can_run(const struct ggml_tensor * src0, const struct ggml_tensor * src1, const struct ggml_tensor * dst) {
    return ggml_xdna_whole_select(src0, src1, dst) != nullptr;
}

static enum ggml_status ggml_xdna_whole_run(struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    ggml_xdna_whole_matmul * wrt_p = ggml_xdna_whole_select(src0, src1, dst);
    if (!wrt_p) return GGML_STATUS_FAILED;
    auto t_total0=std::chrono::high_resolution_clock::now();
    auto & wrt = *wrt_p;
    auto & rt = ggml_xdna_bf16_matmul_get();
    std::lock_guard<std::mutex> lock(wrt.mutex);
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    const int64_t n_align = (&wrt == &ggml_xdna_whole_n16_get()) ? 16 : (&wrt == &ggml_xdna_whole_n32_get()) ? 32 : (&wrt == &ggml_xdna_whole_n64_get()) ? 64 : 128;
    const int64_t Nchunk = n_align;
    const int64_t Kchunk = []{ const char*e=getenv("GGML_XDNA_WHOLE_KCHUNK"); return e&&e[0]?std::max<int64_t>(64,atoll(e)):2048; }();
    const int64_t Mchunk = 7680;
    const int64_t Kp_max = std::min(K, Kchunk);
    const int64_t Kp_max_pad = (Kp_max + 63) / 64 * 64;
    const int64_t Mp_max_pad = (std::min(M, Mchunk) + 255) / 256 * 256;
    const int64_t Np_fixed = Nchunk;

    const size_t a_bytes = (size_t)Mp_max_pad * Kp_max_pad * 2;
    const size_t b_bytes = (size_t)Kp_max_pad * Np_fixed * 2;
    const size_t c_bytes = (size_t)Mp_max_pad * Np_fixed * 2;
    if (a_bytes > wrt.max_a || b_bytes > wrt.max_b || c_bytes > wrt.max_c) return GGML_STATUS_FAILED;

    uint16_t * a = wrt.a_map;
    uint16_t * b = wrt.b_map;
    uint16_t * c = wrt.c_map;
    auto tf0=std::chrono::high_resolution_clock::now();
    if (wrt.acc_buf.size() < (size_t)M*N) wrt.acc_buf.resize((size_t)M*N);
    std::fill(wrt.acc_buf.begin(), wrt.acc_buf.begin() + (size_t)M*N, 0.0f);
    auto tf1=std::chrono::high_resolution_clock::now();
    float * acc = wrt.acc_buf.data();
    auto tsu0=std::chrono::high_resolution_clock::now();
    std::lock_guard<std::mutex> rt_lock(rt.mutex);
    const uint16_t * cached = ggml_xdna_get_bf16_src0(rt, src0);
    auto tsu1=std::chrono::high_resolution_clock::now();
    if (getenv("GGML_XDNA_WHOLE_LOG")) GGML_LOG_ERROR("whole_setup: M=%lld K=%lld N=%lld ms=%.2f\n",(long long)M,(long long)K,(long long)N,std::chrono::duration<double,std::milli>(tsu1-tsu0).count());
    for (int64_t n0 = 0; n0 < N; n0 += Nchunk) {
        const int64_t nt = std::min(Nchunk, N - n0);
        const int64_t Np = Np_fixed;
        for (int64_t k0 = 0; k0 < K; k0 += Kchunk) {
            const int64_t kt = std::min(Kchunk, K - k0);
            const int64_t Kp = (kt + 63) / 64 * 64;
            // B: Kp x Np
            auto tb0=std::chrono::high_resolution_clock::now();
            auto bkey = std::make_tuple((const void*)src1->data, n0, nt, k0, kt, Kp, Np);
            xrt::bo * b_bo = wrt.bo_b.get();
            auto bc = wrt.b_bo_cache.find(bkey);
            if (bc != wrt.b_bo_cache.end()) {
                b_bo = bc->second.bo.get();
            } else {
                const size_t b_chunk_bytes = (size_t)Kp * Np * 2;
                auto bbo = std::make_unique<xrt::bo>(*wrt.device, b_chunk_bytes, XRT_BO_FLAGS_HOST_ONLY, wrt.kernel->group_id(4));
                uint16_t * bm = bbo->map<uint16_t *>();
                std::memset(bm, 0, b_chunk_bytes);
                const bool bcol = getenv("GGML_XDNA_WHOLE_BCOL") != nullptr;
                for (int64_t n = 0; n < nt; ++n) {
                    if (src1->type == GGML_TYPE_BF16) {
                        const uint16_t * sp = (const uint16_t *) src1->data + (n0 + n) * K + k0;
                        if (bcol) { for (int64_t k = 0; k < kt; ++k) bm[n * Kp + k] = sp[k]; }
                        else { for (int64_t k = 0; k < kt; ++k) bm[k * Np + n] = sp[k]; }
                    } else if (src1->type == GGML_TYPE_F16) {
                        const ggml_fp16_t * sp = (const ggml_fp16_t *) src1->data + (n0 + n) * K + k0;
                        if (bcol) { for (int64_t k = 0; k < kt; ++k) bm[n * Kp + k] = ggml_xdna_f32_to_bf16(ggml_fp16_to_fp32(sp[k])); }
                        else { for (int64_t k = 0; k < kt; ++k) bm[k * Np + n] = ggml_xdna_f32_to_bf16(ggml_fp16_to_fp32(sp[k])); }
                    } else if (src1->type == GGML_TYPE_F32) {
                        const float * sp = (const float *) src1->data + (n0 + n) * K + k0;
                        if (bcol) { for (int64_t k = 0; k < kt; ++k) bm[n * Kp + k] = ggml_xdna_f32_to_bf16(sp[k]); }
                        else { for (int64_t k = 0; k < kt; ++k) bm[k * Np + n] = ggml_xdna_f32_to_bf16(sp[k]); }
                    }
                }
                bbo->sync(XCL_BO_SYNC_BO_TO_DEVICE, b_chunk_bytes, 0);
                b_bo = bbo.get();
                wrt.b_bo_cache[bkey] = {std::move(bbo), bm, b_chunk_bytes};
                wrt.b_bo_cache_bytes += b_chunk_bytes;
                if (wrt.b_bo_cache_bytes > (size_t)512*1024*1024) { wrt.b_bo_cache.clear(); wrt.b_bo_cache_bytes = 0; }
            }
            auto tb1=std::chrono::high_resolution_clock::now();
            double ms_b=std::chrono::duration<double,std::milli>(tb1-tb0).count();

            for (int64_t m0 = 0; m0 < M; m0 += Mchunk) {
                const int64_t mt = std::min(Mchunk, M - m0);
                const int64_t Mp = (mt + 255) / 256 * 256;
                auto ta0=std::chrono::high_resolution_clock::now();
                const void * a_key_src = cached ? (const void*)cached : src0->data;
                auto akey = std::make_tuple(a_key_src, m0, k0, mt, kt, Mp, Kp);
                xrt::bo * a_bo = wrt.bo_a.get();
                auto ac = wrt.a_bo_cache.find(akey);
                if (ac != wrt.a_bo_cache.end()) {
                    a_bo = ac->second.bo.get();
                } else {
                    const size_t a_chunk_bytes = (size_t)Mp * Kp * 2;
                    auto abo = std::make_unique<xrt::bo>(*wrt.device, a_chunk_bytes, XRT_BO_FLAGS_HOST_ONLY, wrt.kernel->group_id(3));
                    uint16_t * am = abo->map<uint16_t *>();
                    if (cached && Mp == mt && Kp == kt && K == Kp && k0 == 0) {
                        std::memcpy(am, cached + m0 * K, (size_t)mt * Kp * 2);
                    } else if (cached && Mp == mt && Kp == kt) {
                        for (int64_t m = 0; m < mt; ++m) std::memcpy(am + m * Kp, cached + (m0 + m) * K + k0, (size_t)kt * 2);
                    } else {
                        std::memset(am, 0, a_chunk_bytes);
                        for (int64_t m = 0; m < mt; ++m) {
                            if (cached) {
                                std::memcpy(am + m * Kp, cached + (m0 + m) * K + k0, (size_t)kt * 2);
                            } else if (src0->type == GGML_TYPE_Q8_0) {
                                const block_q8_0 * blocks = (const block_q8_0 *) src0->data + ((m0 + m) * K + k0) / QK8_0;
                                std::vector<float> tmp(kt);
                                dequantize_row_q8_0(blocks, tmp.data(), kt);
                                for (int64_t k = 0; k < kt; ++k) am[m * Kp + k] = ggml_xdna_f32_to_bf16(tmp[k]);
                            } else if (src0->type == GGML_TYPE_F16) {
                                const ggml_fp16_t * sp2 = (const ggml_fp16_t *) src0->data + (m0 + m) * K + k0;
                                for (int64_t k = 0; k < kt; ++k) am[m * Kp + k] = ggml_xdna_f32_to_bf16(ggml_fp16_to_fp32(sp2[k]));
                            } else if (src0->type == GGML_TYPE_F32) {
                                const float * sp2 = (const float *) src0->data + (m0 + m) * K + k0;
                                for (int64_t k = 0; k < kt; ++k) am[m * Kp + k] = ggml_xdna_f32_to_bf16(sp2[k]);
                            }
                        }
                    }
                    abo->sync(XCL_BO_SYNC_BO_TO_DEVICE, a_chunk_bytes, 0);
                    a_bo = abo.get();
                    wrt.a_bo_cache[akey] = {std::move(abo), am, a_chunk_bytes};
                    wrt.a_bo_cache_bytes += a_chunk_bytes;
                    // no eviction; A cache bounded by model size
                }
                auto ta1=std::chrono::high_resolution_clock::now();

                auto ikey = std::make_tuple(Mp, Kp, Np);
                uint32_t * insts = nullptr;
                int64_t ninst = 0;
                auto ic = wrt.inst_cache.find(ikey);
                if (ic != wrt.inst_cache.end()) {
                    insts = ic->second.words.data();
                    ninst = (int64_t)ic->second.words.size();
                } else {
                    ninst = wrt.dispatch((int32_t)Mp, (int32_t)Kp, (int32_t)Np, &insts);
                    if (ninst < 0) {
                        GGML_LOG_ERROR("%s: dispatch failed for M=%lld K=%lld N=%lld\n", __func__, (long long)Mp, (long long)Kp, (long long)Np);
                        return GGML_STATUS_FAILED;
                    }
                    wrt.inst_cache[ikey] = {std::vector<uint32_t>(insts, insts + ninst)};
                    insts = wrt.inst_cache[ikey].words.data();
                }
                if ((size_t)ninst * 4 > wrt.max_instr) return GGML_STATUS_FAILED;
                if (wrt.last_inst_key != ikey) {
                    std::memcpy(wrt.instr_map, insts, (size_t)ninst * 4);
                    wrt.bo_instr->sync(XCL_BO_SYNC_BO_TO_DEVICE, (size_t)ninst * 4, 0);
                    wrt.last_inst_key = ikey;
                    wrt.last_ninst = (size_t)ninst;
                }

                auto t0=std::chrono::high_resolution_clock::now();
                wrt.run->set_arg(0, 3);
                wrt.run->set_arg(1, *wrt.bo_instr);
                wrt.run->set_arg(2, (uint32_t)ninst);
                wrt.run->set_arg(3, *a_bo);
                wrt.run->set_arg(4, *b_bo);
                wrt.run->set_arg(5, *wrt.bo_c);
                wrt.run->start();
                wrt.run->wait2();
                wrt.bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE, (size_t)Mp * Np * 2, 0);
                auto t1=std::chrono::high_resolution_clock::now();
                for (int64_t m = 0; m < mt; ++m) {
                    float * acc_row = acc + (m0 + m) * N + n0;
                    const uint16_t * c_row = c + m * Np;
                    int64_t n = 0;
#if defined(__AVX2__)
                    for (; n + 8 <= nt; n += 8) {
                        __m128i bv = _mm_loadu_si128((const __m128i *)(c_row + n));
                        __m256i iv = _mm256_slli_epi32(_mm256_cvtepu16_epi32(bv), 16);
                        __m256 cv = _mm256_castsi256_ps(iv);
                        __m256 av = _mm256_loadu_ps(acc_row + n);
                        _mm256_storeu_ps(acc_row + n, _mm256_add_ps(av, cv));
                    }
#endif
                    for (; n < nt; ++n) acc_row[n] += ggml_xdna_bf16_to_f32(c_row[n]);
                }
                auto t2=std::chrono::high_resolution_clock::now();
                double ms_run=std::chrono::duration<double,std::milli>(t1-t0).count();
                double ms_acc=std::chrono::duration<double,std::milli>(t2-t1).count();
                double ms_a=std::chrono::duration<double,std::milli>(ta1-ta0).count();
                if (getenv("GGML_XDNA_WHOLE_LOG")) GGML_LOG_ERROR("whole: M=%lld K=%lld N=%lld Mp=%lld Kp=%lld Np=%lld A=%.2fms B=%.2fms run=%.2fms acc=%.2fms\n",(long long)mt,(long long)kt,(long long)nt,(long long)Mp,(long long)Kp,(long long)Np,ms_a,ms_b,ms_run,ms_acc);
            }
        }
    }
    auto tloop1=std::chrono::high_resolution_clock::now();
    if (getenv("GGML_XDNA_WHOLE_LOG")) GGML_LOG_ERROR("whole_loop: M=%lld K=%lld N=%lld ms=%.2f\n",(long long)M,(long long)K,(long long)N,std::chrono::duration<double,std::milli>(tloop1-tsu1).count());

    auto ts0=std::chrono::high_resolution_clock::now();
    constexpr int64_t BS = 64;
    if (dst->type == GGML_TYPE_F32) {
        float * out = (float *)dst->data;
        for (int64_t m0s = 0; m0s < M; m0s += BS)
            for (int64_t n0s = 0; n0s < N; n0s += BS)
                for (int64_t m = m0s; m < std::min(M, m0s + BS); ++m)
                    for (int64_t n = n0s; n < std::min(N, n0s + BS); ++n)
                        out[n * M + m] = acc[m * N + n];
    } else {
        uint16_t * out = (uint16_t *)dst->data;
        for (int64_t m0s = 0; m0s < M; m0s += BS)
            for (int64_t n0s = 0; n0s < N; n0s += BS)
                for (int64_t m = m0s; m < std::min(M, m0s + BS); ++m)
                    for (int64_t n = n0s; n < std::min(N, n0s + BS); ++n)
                        out[n * M + m] = ggml_xdna_f32_to_bf16(acc[m * N + n]);
    }
    auto t_total1=std::chrono::high_resolution_clock::now();
    double ms=std::chrono::duration<double,std::milli>(t_total1-t_total0).count();
    double ms_fill=std::chrono::duration<double,std::milli>(tf1-tf0).count();
    double ms_store=std::chrono::duration<double,std::milli>(t_total1-ts0).count();
    if (getenv("GGML_XDNA_WHOLE_LOG")) GGML_LOG_ERROR("whole_total: M=%lld K=%lld N=%lld ms=%.2f fill=%.2fms store=%.2fms\n",(long long)M,(long long)K,(long long)N,ms,ms_fill,ms_store);
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_xdna_bf16_matmul_run(struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (ggml_xdna_whole_can_run(src0, src1, dst)) {
        return ggml_xdna_whole_run(dst);
    }
    auto & rt = ggml_xdna_bf16_matmul_get();
    std::lock_guard<std::mutex> lock(rt.mutex);
    if (!ggml_xdna_bf16_matmul_init(rt)) {
        return GGML_STATUS_FAILED;
    }

    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];

    try {
        auto *a = rt.bo_a->map<uint16_t *>();
        auto *b = rt.bo_b->map<uint16_t *>();
        auto *c = rt.bo_c->map<uint16_t *>();
        std::vector<float> acc(XDNA_MM_TILE * XDNA_MM_TILE);

        xrt::run run(*rt.kernel);
        run.set_arg(0, (unsigned int) 3);
        run.set_arg(1, *rt.bo_instr);
        run.set_arg(2, rt.instr.size());
        run.set_arg(3, *rt.bo_a);
        run.set_arg(4, *rt.bo_b);
        run.set_arg(5, *rt.bo_c);

        using clk = std::chrono::steady_clock;
        auto t0 = clk::now();
        double t_load = 0, t_stod = 0, t_kern = 0, t_sfr = 0, t_accu = 0;
        int64_t nk = 0;

        for (int64_t m0 = 0; m0 < M; m0 += XDNA_MM_TILE) {
            const int mt = (int) std::min<int64_t>(XDNA_MM_TILE, M - m0);
            for (int64_t n0 = 0; n0 < N; n0 += XDNA_MM_TILE) {
                const int nt = (int) std::min<int64_t>(XDNA_MM_TILE, N - n0);
                std::fill(acc.begin(), acc.end(), 0.0f);

                for (int64_t k0 = 0; k0 < K; k0 += XDNA_MM_TILE) {
                    const int kt = (int) std::min<int64_t>(XDNA_MM_TILE, K - k0);
                    auto t = clk::now();
                    ggml_xdna_load_a_tile(a, rt, src0, m0, k0, mt, kt);
                    ggml_xdna_load_b_tile(b, src1, n0, k0, nt, kt);
                    t_load += std::chrono::duration<double>(clk::now() - t).count();

                    t = clk::now();
                    rt.bo_a->sync(XCL_BO_SYNC_BO_TO_DEVICE);
                    rt.bo_b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
                    t_stod += std::chrono::duration<double>(clk::now() - t).count();

                    t = clk::now();
                    run.start();
                    const auto state = run.wait();
                    t_kern += std::chrono::duration<double>(clk::now() - t).count();
                    if (state != ERT_CMD_STATE_COMPLETED) {
                        GGML_LOG_ERROR("%s: XDNA kernel failed, state=%d\n", __func__, (int) state);
                        return GGML_STATUS_FAILED;
                    }

                    t = clk::now();
                    rt.bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                    t_sfr += std::chrono::duration<double>(clk::now() - t).count();

                    t = clk::now();
                    for (int m = 0; m < mt; ++m) {
                        for (int n = 0; n < nt; ++n) {
                            acc[m * XDNA_MM_TILE + n] += ggml_xdna_bf16_to_f32(c[m * XDNA_MM_TILE + n]);
                        }
                    }
                    t_accu += std::chrono::duration<double>(clk::now() - t).count();
                    ++nk;
                }

                if (dst->type == GGML_TYPE_F32) {
                    float *d = (float *) dst->data;
                    for (int m = 0; m < mt; ++m) {
                        for (int n = 0; n < nt; ++n) {
                            d[(m0 + m) + (n0 + n) * M] = acc[m * XDNA_MM_TILE + n];
                        }
                    }
                } else {
                    uint16_t *d = (uint16_t *) dst->data;
                    for (int m = 0; m < mt; ++m) {
                        for (int n = 0; n < nt; ++n) {
                            d[(m0 + m) + (n0 + n) * M] = ggml_xdna_f32_to_bf16(acc[m * XDNA_MM_TILE + n]);
                        }
                    }
                }
            }
        }
        const double total = std::chrono::duration<double>(clk::now() - t0).count();
        GGML_LOG_ERROR("%s: M=%lld K=%lld N=%lld nk=%lld total=%.3fs load=%.3f stod=%.3f kern=%.3f sfr=%.3f accu=%.3f\n",
            __func__, (long long)M, (long long)K, (long long)N, (long long)nk, total, t_load, t_stod, t_kern, t_sfr, t_accu);
        return GGML_STATUS_SUCCESS;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("%s: XDNA matmul run failed: %s\n", __func__, e.what());
        return GGML_STATUS_FAILED;
    }
}

//
// Backend buffer type
//

static ggml_backend_buffer_type_t ggml_backend_xdna_device_get_buffer_type(ggml_backend_dev_t dev);

static ggml_backend_buffer_t ggml_backend_xdna_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_UNUSED(buft);
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_type()->iface.alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    if (buffer == nullptr) {
        return nullptr;
    }
    // keep buft as XDNA buft so scheduler can see ownership, but memory is host-backed for now
    buffer->buft = buft;
    return buffer;
}

static size_t ggml_backend_xdna_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return ggml_backend_cpu_buffer_type()->iface.get_alignment(ggml_backend_cpu_buffer_type());
}

static size_t ggml_backend_xdna_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return ggml_backend_buft_get_max_size(ggml_backend_cpu_buffer_type());
}

static bool ggml_backend_xdna_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return true;
}

static const char * ggml_backend_xdna_buffer_type_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t dev = buft->device;
    return dev ? ggml_backend_dev_name(dev) : GGML_XDNA_NAME;
}

static const struct ggml_backend_buffer_type_i ggml_backend_xdna_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_xdna_buffer_type_name,
    /* .alloc_buffer     = */ ggml_backend_xdna_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ NULL,
    /* .get_alignment    = */ ggml_backend_xdna_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_xdna_buffer_type_get_max_size,
    /* .get_alloc_size   = */ NULL,
    /* .get_alloc_size_n = */ NULL,
    /* .is_host          = */ ggml_backend_xdna_buffer_type_is_host,
};

//
// Backend
//

static const char * ggml_backend_xdna_get_name(ggml_backend_t backend) {
    ggml_backend_xdna_context * ctx = (ggml_backend_xdna_context *) backend->context;
    return ctx->name.c_str();
}

static void ggml_backend_xdna_free(ggml_backend_t backend) {
    ggml_backend_xdna_context * ctx = (ggml_backend_xdna_context *) backend->context;
    delete ctx;
    delete backend;
}

static ggml_backend_buffer_type_t ggml_backend_xdna_get_default_buffer_type(ggml_backend_t backend) {
    return ggml_backend_xdna_device_get_buffer_type(backend->device);
}

static enum ggml_status ggml_backend_xdna_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_UNUSED(backend);
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_NONE || ggml_is_empty(node) ||
            node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW ||
            node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (ggml_xdna_can_mul_mat(node)) {
            const enum ggml_status st = ggml_xdna_bf16_matmul_run(node);
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        GGML_LOG_ERROR("%s: unsupported op %s in XDNA graph\n", __func__, ggml_op_name(node->op));
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

static bool ggml_backend_xdna_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_UNUSED(backend);
    return ggml_xdna_can_mul_mat(op);
}

static bool ggml_backend_xdna_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_UNUSED(backend);
    return ggml_xdna_can_mul_mat(op);
}

static const struct ggml_backend_i ggml_backend_xdna_interface = {
    /* .get_name                = */ ggml_backend_xdna_get_name,
    /* .free                    = */ ggml_backend_xdna_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async      = */ NULL,
    /* .get_tensor_2d_async      = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_xdna_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

//
// Backend device
//

static const char * ggml_backend_xdna_device_get_name(ggml_backend_dev_t dev) {
    const ggml_backend_xdna_device_context * ctx = (const ggml_backend_xdna_device_context *) dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_xdna_device_get_description(ggml_backend_dev_t dev) {
    const ggml_backend_xdna_device_context * ctx = (const ggml_backend_xdna_device_context *) dev->context;
    return ctx->description.c_str();
}

static void ggml_backend_xdna_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_UNUSED(dev);
    // NPU uses shared system memory; report 0 to avoid misleading scheduler decisions until real memory accounting exists
    *free = 0;
    *total = 0;
}

static enum ggml_backend_dev_type ggml_backend_xdna_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_xdna_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    const ggml_backend_xdna_device_context * ctx = (const ggml_backend_xdna_device_context *) dev->context;
    props->name        = ctx->name.c_str();
    props->description = ctx->description.c_str();
    props->type        = GGML_BACKEND_DEVICE_TYPE_ACCEL;
    props->device_id   = ctx->device_id.empty() ? nullptr : ctx->device_id.c_str();
    ggml_backend_xdna_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ true,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ false,
    };
}

static ggml_backend_t ggml_backend_xdna_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_xdna_context * ctx = new ggml_backend_xdna_context;
    ctx->name = ggml_backend_xdna_device_get_name(dev);

    ggml_backend_t backend = new ggml_backend {
        /* .guid      = */ ggml_backend_xdna_guid(),
        /* .iface     = */ ggml_backend_xdna_interface,
        /* .device    = */ dev,
        /* .context   = */ ctx,
    };

    return backend;
}

static ggml_backend_buffer_type_t ggml_backend_xdna_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_xdna_device_context * ctx = (ggml_backend_xdna_device_context *) dev->context;
    ctx->buft = {
        /* .iface   = */ ggml_backend_xdna_buffer_type_interface,
        /* .device  = */ dev,
        /* .context = */ nullptr,
    };
    return &ctx->buft;
}

static ggml_backend_buffer_type_t ggml_backend_xdna_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_xdna_device_get_buffer_type(dev);
}

static bool ggml_backend_xdna_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    return ggml_xdna_can_mul_mat(op);
}

static bool ggml_backend_xdna_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft->device == dev || ggml_backend_buft_is_host(buft);
}

static bool ggml_backend_xdna_device_offload_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    return ggml_xdna_can_mul_mat(op);
}

static const struct ggml_backend_device_i ggml_backend_xdna_device_interface = {
    /* .get_name             = */ ggml_backend_xdna_device_get_name,
    /* .get_description      = */ ggml_backend_xdna_device_get_description,
    /* .get_memory           = */ ggml_backend_xdna_device_get_memory,
    /* .get_type             = */ ggml_backend_xdna_device_get_type,
    /* .get_props            = */ ggml_backend_xdna_device_get_props,
    /* .init_backend         = */ ggml_backend_xdna_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_xdna_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_xdna_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_xdna_device_supports_op,
    /* .supports_buft        = */ ggml_backend_xdna_device_supports_buft,
    /* .offload_op           = */ ggml_backend_xdna_device_offload_op,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

//
// Backend reg
//

struct ggml_backend_xdna_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_xdna_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_XDNA_NAME;
}

static size_t ggml_backend_xdna_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_xdna_reg_context * ctx = (ggml_backend_xdna_reg_context *) reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_xdna_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_xdna_reg_context * ctx = (ggml_backend_xdna_reg_context *) reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static const struct ggml_backend_reg_i ggml_backend_xdna_reg_interface = {
    /* .get_name         = */ ggml_backend_xdna_reg_get_name,
    /* .get_device_count = */ ggml_backend_xdna_reg_get_device_count,
    /* .get_device       = */ ggml_backend_xdna_reg_get_device,
    /* .get_proc_address = */ NULL,
};

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_xdna_reg(void) {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_xdna_reg_context * ctx = new ggml_backend_xdna_reg_context;

            const auto & devices = ggml_xdna_get_devices();
            for (size_t i = 0; i < devices.size(); i++) {
                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_xdna_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ devices[i],
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_xdna_reg_interface,
                /* .context     = */ ctx,
            };

            initialized = true;
        }
    }

    return &reg;
}

GGML_BACKEND_API ggml_backend_t ggml_backend_xdna_init(void) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_xdna_reg(), 0);
    if (dev == nullptr) {
        return nullptr;
    }
    return ggml_backend_dev_init(dev, nullptr);
}

GGML_BACKEND_API bool ggml_backend_is_xdna(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_xdna_guid());
}

GGML_BACKEND_API int ggml_backend_xdna_get_device_count(void) {
    return (int) ggml_xdna_get_devices().size();
}

GGML_BACKEND_DL_IMPL(ggml_backend_xdna_reg)
