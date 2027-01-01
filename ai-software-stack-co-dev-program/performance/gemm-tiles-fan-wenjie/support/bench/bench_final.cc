// SPDX-License-Identifier: MIT
// bench_final.cc - canonical same-binary/same-process interleaved fp32 benchmark.
//
// Variants:
//   official   : spe_mmt4d_v2 fp32 8x32x8 (same harness).
//   lm2c       : k_fp32_m8n64_lm2c from kernels_lm8.s, b64 one-shot pack.
//   f32_wide4  : f32_m8n64_wide4 from kernels_f32_wide.s.
//   f32s_small : k_f32_small_m8n8 from kernels_f32_small.s, own A/B pack.
//
// For every shape: scalar + official correctness first, then interleaved timed
// batches.  Round order rotates so a variant cannot always occupy the same
// position in the measurement window.

#include <sched.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "spe_kernel_common_inner.h"
#include "spe_kernel_cxx_v2.h"
#include "kernel_select.h"

using namespace mlir::speir;
using namespace mlir::speir::spekernel;

extern "C" void k_fp32_m8n64_lm2c(size_t m, size_t kc, const float* a, const float* b64,
                                   float* c, int64_t out_stride, const float* bias,
                                   float lo, float hi);
extern "C" void f32_m8n64_wide4(size_t m, size_t kc, const float* a, const float* b0,
                                const float* b1, float* c, int64_t out_stride_bytes,
                                const float* bias, float lo, float hi, int mode);
extern "C" void k_f32_small_m8n8(size_t k4, const float* a_pack, const float* b_pack,
                                float* c, int64_t c_stride_b, const float* bias);

static double now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<double>(ts.tv_sec) * 1e9 + static_cast<double>(ts.tv_nsec);
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint32_t next_u32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return static_cast<uint32_t>(g_rng >> 16);
}
static float next_f32() {
    return static_cast<float>(static_cast<int32_t>(next_u32() % 2001u) - 1000) * 0.001f;
}

struct Shape {
    int64_t M, N, K;
    bool large;
};

struct Diff {
    double max_abs = 0.0;
    double max_rel = 0.0;
    int64_t bad = 0;
    int64_t exact_diff = 0;
    int64_t exact_equal = 0;
};

static Diff compare_rows(const float* got, int64_t got_stride, const float* ref,
                         int64_t ref_stride, int64_t M, int64_t N) {
    Diff d;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            const float gv = got[m * got_stride + n];
            const float rv = ref[m * ref_stride + n];
            const double ad = std::fabs(static_cast<double>(gv) - static_cast<double>(rv));
            const double rel = ad / (std::fabs(static_cast<double>(rv)) + 1e-8);
            d.max_abs = std::max(d.max_abs, ad);
            d.max_rel = std::max(d.max_rel, rel);
            if (ad > 1e-4 && rel > 1e-2) ++d.bad;
            if (gv != rv) ++d.exact_diff;
            else ++d.exact_equal;
        }
    }
    return d;
}

static double median_value(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static double time_pack(const char* variant, int iters, const std::function<void()>& pack) {
    pack();
    const double t0 = now_ns();
    for (int i = 0; i < iters; ++i) {
        pack();
        // Prevent the compiler from deleting repeated identical stores.
        asm volatile("" ::: "memory");
    }
    const double t1 = now_ns();
    const double ns = (t1 - t0) / static_cast<double>(iters);
    printf("PACK {\"variant\":\"%s\",\"pack_iters\":%d,\"pack_ns\":%.3f}\n",
           variant, iters, ns);
    fflush(stdout);
    return ns;
}

struct Runner {
    std::string name;
    bool enabled = true;
    std::string skip_reason;
    std::vector<float> out;
    double pack_ns = 0.0;
    Diff scalar_diff;
    Diff official_diff;
    bool scalar_pass = false;
    bool official_tolerance_pass = false;
    bool pass = false;
    std::function<void()> call;
};

static void print_skip(const std::string& session, const Shape& s, const std::string& name,
                       const std::string& reason) {
    printf("RESULT {\"session\":\"%s\",\"variant\":\"%s\",\"M\":%lld,\"N\":%lld,\"K\":%lld,"
           "\"dtype\":\"fp32\",\"pass\":null,\"skipped\":true,\"skip_reason\":\"%s\","
           "\"iters\":null,\"warmup\":null,\"rounds\":null,\"min_ns\":null,\"median_ns\":null,"
           "\"gops\":null,\"bytes\":%lld,\"bw_gbs\":null,\"bw_pct\":null,\"ai\":null,"
           "\"rel_pct\":null,\"pack_ns\":null}\n",
           session.c_str(), name.c_str(), static_cast<long long>(s.M),
           static_cast<long long>(s.N), static_cast<long long>(s.K), reason.c_str(),
           static_cast<long long>(4 * (s.M * s.K + s.K * s.N + s.M * s.N)));
    fflush(stdout);
}

static int run_shape(const std::string& session, const Shape& sh, int large_iters,
                     int large_warmup, int large_rounds, int small_iters,
                     int small_warmup, int small_rounds, int cpu_arg) {
    const int64_t M = sh.M, N = sh.N, K = sh.K;
    if (M % 8 != 0 || N % 8 != 0 || K % 8 != 0) {
        printf("ERR unsupported shape M%%8==0,N%%8==0,K%%8==0: %lld %lld %lld\n",
               static_cast<long long>(M), static_cast<long long>(N),
               static_cast<long long>(K));
        return 2;
    }

    const int iters = sh.large ? large_iters : small_iters;
    const int warmup = sh.large ? large_warmup : small_warmup;
    const int rounds = sh.large ? large_rounds : small_rounds;
    const int64_t mc = M / 8;
    const int64_t nc = (N + 31) / 32;
    const int64_t kc = K / 8;
    const int64_t ng = nc / 2;  // only valid when N % 64 == 0
    const int64_t out_pitch = nc * 32;
    const int64_t lhs_count = mc * kc * 64;
    const int64_t rhs_count = nc * kc * 256;
    const int64_t b64_count = (N % 64 == 0) ? ng * kc * 512 : 0;

    printf("SHAPE {\"session\":\"%s\",\"M\":%lld,\"N\":%lld,\"K\":%lld,\"large\":%s,"
           "\"iters\":%d,\"warmup\":%d,\"rounds\":%d,\"out_pitch\":%lld}\n",
           session.c_str(), static_cast<long long>(M), static_cast<long long>(N),
           static_cast<long long>(K), sh.large ? "true" : "false", iters, warmup, rounds,
           static_cast<long long>(out_pitch));
    const auto policy_cached = gemm_select::select_fp32(M, N, K, true);
    const auto policy_uncached = gemm_select::select_fp32(M, N, K, false);
    printf("POLICY {\"session\":\"%s\",\"dtype\":\"fp32\",\"M\":%lld,\"N\":%lld,\"K\":%lld,"
           "\"pack_cached\":true,\"selected\":\"%s\",\"cost_ns\":%.3f,"
           "\"uncached_selected\":\"%s\",\"uncached_cost_ns\":%.3f}\n",
           session.c_str(), static_cast<long long>(M), static_cast<long long>(N),
           static_cast<long long>(K), gemm_select::name(policy_cached.kernel),
           policy_cached.cost_ns, gemm_select::name(policy_uncached.kernel),
           policy_uncached.cost_ns);
    fflush(stdout);

    // --- A100 core selection / affinity ---
    std::vector<SpineCoreInfo> cores;
    if (!SpineCoreInfo::GetSpineCoreInfo(cores) || cores.empty()) {
        printf("ERR GetSpineCoreInfo failed\n");
        return 3;
    }
    const SpineCoreInfo* chosen = nullptr;
    for (const auto& c : cores) {
        if (static_cast<int>(c.arch_info.fields.vector_info) == 128) {
            chosen = &c;
            break;
        }
    }
    if (!chosen) {
        printf("ERR no core with vector_info=128\n");
        return 4;
    }
    // /proc/set_ai_thread can migrate/extend the allowed mask asynchronously;
    // retry the requested A100 candidate and then other vector-128 cores.
    std::vector<int> candidates;
    auto push_candidate = [&](int id) {
        if (std::find(candidates.begin(), candidates.end(), id) == candidates.end())
            candidates.push_back(id);
    };
    if (cpu_arg >= 0) push_candidate(cpu_arg);
    push_candidate(static_cast<int>(chosen->core_id));
    for (const auto& c : cores) {
        if (static_cast<int>(c.arch_info.fields.vector_info) == 128)
            push_candidate(static_cast<int>(c.core_id));
    }

    auto request_ai_thread = []() {
        FILE* f = std::fopen("/proc/set_ai_thread", "w");
        if (!f) return false;
        std::fprintf(f, "%d\n", static_cast<int>(::getpid()));
        std::fclose(f);
        return true;
    };

    int cpu = -1;
    for (int attempt = 0; attempt < 300 && cpu < 0; ++attempt) {
        // The board's AI-thread mask can be released/migrated around core
        // probing; re-request it from the benchmark PID before retrying.
        if (attempt % 10 == 0) request_ai_thread();
        for (int id : candidates) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(id, &set);
            if (sched_setaffinity(0, sizeof(set), &set) == 0) {
                cpu = id;
                break;
            }
        }
        if (cpu < 0) usleep(10000);
    }
    if (cpu < 0) {
        perror("sched_setaffinity");
        printf("ERR affinity failed after retries; current cpu=%d requested=%d\n",
               sched_getcpu(), cpu_arg);
        return 5;
    }
    usleep(1000);
    int cur_cpu = sched_getcpu();
    uint64_t march = 0;
    for (const auto& c : cores) {
        if (static_cast<int>(c.core_id) == cur_cpu) march = c.arch_info.value;
    }
    if (march == 0) march = chosen->arch_info.value;
    printf("INFO session=%s pinned_cpu=%d sched_getcpu=%d march=0x%llx\n",
           session.c_str(), cpu, cur_cpu, static_cast<unsigned long long>(march));

    // --- Official packed inputs.  Fill valid B columns; pad N<32 with zero. ---
    std::vector<float> lhs(static_cast<size_t>(lhs_count) + 256, 0.0f);
    std::vector<float> rhs(static_cast<size_t>(rhs_count) + 2048, 0.0f);
    std::vector<float> bias(static_cast<size_t>(N) + 128, 0.0f);
    for (int64_t i = 0; i < lhs_count; ++i) lhs[static_cast<size_t>(i)] = next_f32();
    for (int64_t ni = 0; ni < nc; ++ni) {
        const int64_t nvalid = std::min<int64_t>(32, N - ni * 32);
        for (int64_t kb = 0; kb < kc; ++kb) {
            for (int64_t j = 0; j < 8; ++j) {
                for (int64_t n = 0; n < nvalid; ++n) {
                    rhs[static_cast<size_t>((ni * kc + kb) * 256 + j * 32 + n)] = next_f32();
                }
            }
        }
    }
    for (int64_t i = 0; i < N; ++i) {
        bias[static_cast<size_t>(i)] = next_f32();
    }

    // Row-major unpack and scalar reference are deliberately allocated and
    // computed after the official output buffer and first official call.
    // rhs/bias/b64/out_ref are placed consecutively; extra large
    // reference buffers before out_ref can change physical cache-set mapping
    // and make the official kernel's timings non-comparable.

    // --- Official function / epilogue / strides. ---
    using L = ConstPackedPtr<float, Tile2D<8, 8>>;
    using R = ConstPackedPtr<float, Tile2D_T<32, 8>>;
    using O = PackedPtr<float, Tile2D<1, 1>>;
    auto official_fn = get_spe_mmt4d_function_v2<L, R, O>(
        march, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    if (!official_fn) {
        printf("ERR official lookup failed\n");
        return 6;
    }
    using Bias = EpilogueBiasType<EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>;
    spe_epilogue_params_t<float> epi{};
    epi.parameters.AddBias.bias = bias.data();
    epi.parameters.AddBias.bias_stride_0 = 32 * static_cast<int64_t>(sizeof(Bias));
    epi.parameters.AddBias.bias_stride_1 = static_cast<int64_t>(sizeof(Bias));
    epi.parameters.MinMaxClip.f_min_value = -std::numeric_limits<float>::max();
    epi.parameters.MinMaxClip.f_max_value = std::numeric_limits<float>::max();
    const float lo = epi.parameters.MinMaxClip.f_min_value;
    const float hi = epi.parameters.MinMaxClip.f_max_value;

    std::array<int64_t, 2> lhs_stride = {kc * 8 * 8 * 4, 8 * 8 * 4};
    std::array<int64_t, 2> rhs_stride = {kc * 32 * 8 * 4, 32 * 8 * 4};
    std::array<int64_t, 2> out_stride = {8 * nc * 32 * 4, nc * 32 * 4};

    // lm2c b64 one-shot layout: [n64][kc][8k][64n].
    // Allocate and pack it before the official output (canonical memory layout).
    std::vector<float> b64(static_cast<size_t>(b64_count) + 2048, 0.0f);
    auto pack_lm2c = [&]() {
        for (int64_t g = 0; g < ng; ++g) {
            for (int64_t k = 0; k < kc; ++k) {
                for (int64_t j = 0; j < 8; ++j) {
                    const float* s0 = &rhs[static_cast<size_t>(
                        ((2 * g + 0) * kc + k) * 256 + j * 32)];
                    const float* s1 = &rhs[static_cast<size_t>(
                        ((2 * g + 1) * kc + k) * 256 + j * 32)];
                    float* d = &b64[static_cast<size_t>(
                        (g * kc + k) * 512 + j * 64)];
                    std::memcpy(d, s0, 32 * sizeof(float));
                    std::memcpy(d + 32, s1, 32 * sizeof(float));
                }
            }
        }
    };
    pack_lm2c();

    std::vector<float> c_official(static_cast<size_t>(M) * out_pitch + 256, 0.0f);
    auto call_official = [&]() {
        official_fn(lhs.data(), 0, lhs_stride, rhs.data(), 0, rhs_stride,
                   c_official.data(), 0, out_stride, M, N, K, 0, 0, &epi);
    };
    call_official();

    // Unpack row-major A/B only after the official first call.  This keeps
    // the official output allocation in the canonical memory layout.
    std::vector<float> a_row(static_cast<size_t>(M) * K);
    std::vector<float> b_row(static_cast<size_t>(K) * N);
    for (int64_t mi = 0; mi < mc; ++mi) {
        for (int64_t kb = 0; kb < kc; ++kb) {
            for (int64_t j = 0; j < 8; ++j) {
                for (int64_t k = 0; k < 8; ++k) {
                    a_row[static_cast<size_t>((mi * 8 + j) * K + kb * 8 + k)] =
                        lhs[static_cast<size_t>((mi * kc + kb) * 64 + j * 8 + k)];
                }
            }
        }
    }
    for (int64_t ni = 0; ni < nc; ++ni) {
        const int64_t nvalid = std::min<int64_t>(32, N - ni * 32);
        for (int64_t kb = 0; kb < kc; ++kb) {
            for (int64_t j = 0; j < 8; ++j) {
                for (int64_t n = 0; n < nvalid; ++n) {
                    b_row[static_cast<size_t>((kb * 8 + j) * N + ni * 32 + n)] =
                        rhs[static_cast<size_t>((ni * kc + kb) * 256 + j * 32 + n)];
                }
            }
        }
    }

    // Scalar reference: k-order accumulation, then bias.
    std::vector<float> c_scalar(static_cast<size_t>(M) * N, 0.0f);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                acc += a_row[static_cast<size_t>(m * K + k)] *
                       b_row[static_cast<size_t>(k * N + n)];
            }
            c_scalar[static_cast<size_t>(m * N + n)] = acc + bias[static_cast<size_t>(n)];
        }
    }

    // f32s_small own pack: A replicated over 8 n-lanes, B natural [k][n].
    const int64_t k4 = K / 4;
    const int64_t nc8 = N / 8;
    const size_t a_pack_count = static_cast<size_t>(mc) * k4 * 8 * 32;
    const size_t b_pack_count = static_cast<size_t>(nc8) * K * 8;
    std::vector<float> apack(a_pack_count);
    std::vector<float> bpack(b_pack_count);
    auto pack_f32s = [&]() {
        for (int64_t mi = 0; mi < mc; ++mi) {
            float* d = apack.data() + static_cast<size_t>(mi) * k4 * 8 * 32;
            for (int64_t g = 0; g < k4; ++g) {
                for (int64_t m = 0; m < 8; ++m) {
                    for (int64_t s = 0; s < 4; ++s) {
                        const float av = a_row[static_cast<size_t>(
                            (mi * 8 + m) * K + 4 * g + s)];
                        float* dst = d + static_cast<size_t>((g * 8 + m) * 32 + s * 8);
                        for (int n = 0; n < 8; ++n) dst[n] = av;
                    }
                }
            }
        }
        for (int64_t ni = 0; ni < nc8; ++ni) {
            float* d = bpack.data() + static_cast<size_t>(ni) * K * 8;
            for (int64_t k = 0; k < K; ++k) {
                for (int n = 0; n < 8; ++n) {
                    d[static_cast<size_t>(k * 8 + n)] =
                        b_row[static_cast<size_t>(k * N + ni * 8 + n)];
                }
            }
        }
    };

    // --- Runners.  Official is always present; self variants are shape-gated. ---
    std::vector<Runner> runners;
    Runner official;
    official.name = "official";
    official.out = c_official;
    official.call = call_official;
    runners.push_back(std::move(official));

    const bool wide_supported = (M % 8 == 0 && N % 64 == 0 && K % 8 == 0);
    if (wide_supported) {
        Runner lm2c;
        lm2c.name = "lm2c";
        lm2c.out.assign(static_cast<size_t>(M) * N, 0.0f);
        lm2c.pack_ns = time_pack("lm2c", sh.large ? 100 : 1000, pack_lm2c);
        lm2c.call = [&, out = lm2c.out.data()]() {
            for (int64_t mi = 0; mi < M; mi += 8) {
                const int64_t mr = std::min<int64_t>(8, M - mi);
                const float* a = lhs.data() + static_cast<size_t>((mi / 8) * kc * 64);
                float* c = out + static_cast<size_t>(mi) * N;
                for (int64_t ni = 0; ni < N; ni += 64) {
                    const float* b = b64.data() +
                                     static_cast<size_t>((ni / 64) * kc * 512);
                    k_fp32_m8n64_lm2c(static_cast<size_t>(mr), static_cast<size_t>(kc),
                                      a, b, c + ni, N * 4, bias.data() + ni, lo, hi);
                }
            }
        };
        runners.push_back(std::move(lm2c));

        Runner wide;
        wide.name = "f32_wide4";
        wide.out.assign(static_cast<size_t>(M) * N, 0.0f);
        // Unbounded clip window for the wide4 variant.
        const float custom_lo = -std::numeric_limits<float>::infinity();
        const float custom_hi = std::numeric_limits<float>::infinity();
        wide.call = [&, out = wide.out.data(), custom_lo, custom_hi]() {
            for (int64_t mi = 0; mi < M; mi += 8) {
                const int64_t mr = std::min<int64_t>(8, M - mi);
                const float* a = lhs.data() + static_cast<size_t>((mi / 8) * kc * 64);
                float* c = out + static_cast<size_t>(mi) * N;
                for (int64_t ni = 0; ni < N; ni += 64) {
                    const float* b0 = rhs.data() +
                                      static_cast<size_t>((ni / 32) * kc * 256);
                    const float* b1 = rhs.data() +
                                      static_cast<size_t>((ni / 32 + 1) * kc * 256);
                    f32_m8n64_wide4(static_cast<size_t>(mr), static_cast<size_t>(kc),
                                    a, b0, b1, c + ni, N * 4, bias.data() + ni,
                                    custom_lo, custom_hi, 0);
                }
            }
        };
        runners.push_back(std::move(wide));
    } else {
        print_skip(session, sh, "lm2c", "requires M%8==0,N%64==0,K%8==0");
        print_skip(session, sh, "f32_wide4", "requires M%8==0,N%64==0,K%8==0");
    }

    // Declared scope: small MN tiles only (M,N <= 16); larger shapes use lm2c/f32_wide4.
    const bool small_policy = (M <= 16 && N <= 16 && M % 8 == 0 && N % 8 == 0 && K % 8 == 0);
    if (small_policy) {
        Runner fs;
        fs.name = "f32s_small";
        fs.out.assign(static_cast<size_t>(M) * N, 0.0f);
        fs.pack_ns = time_pack("f32s_small", sh.large ? 100 : 2000, pack_f32s);
        fs.call = [&, out = fs.out.data()]() {
            for (int64_t mi = 0; mi < mc; ++mi) {
                const float* ap = apack.data() +
                                 static_cast<size_t>(mi) * k4 * 8 * 32;
                float* cbase = out + static_cast<size_t>(mi) * 8 * N;
                for (int64_t ni = 0; ni < nc8; ++ni) {
                    const float* bp = bpack.data() +
                                      static_cast<size_t>(ni) * K * 8;
                    k_f32_small_m8n8(static_cast<size_t>(k4), ap, bp,
                                     cbase + ni * 8, N * 4, bias.data() + ni * 8);
                }
            }
        };
        runners.push_back(std::move(fs));
    } else {
        std::string reason;
        if (M > 16 || N > 16) reason = "declared small-MN policy: M<=16,N<=16";
        else reason = "requires M%8==0,N%8==0,K%8==0";
        print_skip(session, sh, "f32s_small", reason);
    }

    // --- Correctness before timing. ---
    for (Runner& r : runners) {
        r.call();
        if (r.name == "official") {
            r.scalar_diff = compare_rows(c_official.data(), out_pitch,
                                         c_scalar.data(), N, M, N);
            // The official row is the reference for exact_diff_official.
            r.official_diff = Diff{};
            r.official_diff.exact_equal = M * N;
        } else {
            r.scalar_diff = compare_rows(r.out.data(), N, c_scalar.data(), N, M, N);
            r.official_diff = compare_rows(r.out.data(), N, c_official.data(),
                                           out_pitch, M, N);
        }
        r.scalar_pass = r.scalar_diff.bad == 0;
        r.official_tolerance_pass = r.official_diff.bad == 0;
        r.pass = r.scalar_pass && r.official_tolerance_pass;
        printf("CHECK %-11s scalar_pass=%s official_pass=%s pass=%s "
               "max_abs_scalar=%.9g max_abs_official=%.9g "
               "exact_diff_scalar=%lld exact_diff_official=%lld "
               "exact_equal_official=%lld\n",
               r.name.c_str(), r.scalar_pass ? "true" : "false",
               r.official_tolerance_pass ? "true" : "false",
               r.pass ? "true" : "false", r.scalar_diff.max_abs,
               r.official_diff.max_abs,
               static_cast<long long>(r.scalar_diff.exact_diff),
               static_cast<long long>(r.official_diff.exact_diff),
               static_cast<long long>(r.official_diff.exact_equal));
        fflush(stdout);
    }

    // --- Warmup, then rotating interleaved rounds. ---
    for (int w = 0; w < warmup; ++w) {
        for (Runner& r : runners) r.call();
    }

    std::vector<std::vector<double>> per(runners.size(),
                                         std::vector<double>(rounds, 0.0));
    for (int round = 0; round < rounds; ++round) {
        std::vector<size_t> order(runners.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::rotate(order.begin(), order.begin() + (round % runners.size()), order.end());
        for (size_t pos = 0; pos < order.size(); ++pos) {
            Runner& r = runners[order[pos]];
            const double t0 = now_ns();
            for (int it = 0; it < iters; ++it) r.call();
            const double t1 = now_ns();
            const double ns = (t1 - t0) / static_cast<double>(iters);
            per[order[pos]][round] = ns;
            printf("ROUND {\"session\":\"%s\",\"M\":%lld,\"N\":%lld,\"K\":%lld,"
                   "\"variant\":\"%s\",\"round\":%d,\"order\":%zu,\"ns\":%.3f}\n",
                   session.c_str(), static_cast<long long>(M), static_cast<long long>(N),
                   static_cast<long long>(K), r.name.c_str(), round, pos, ns);
            fflush(stdout);
        }
    }

    const int64_t bytes = 4 * (M * K + K * N + M * N);
    double official_median = 0.0;
    for (size_t i = 0; i < runners.size(); ++i) {
        if (runners[i].name == "official") {
            official_median = median_value(per[i]);
            break;
        }
    }

    for (size_t i = 0; i < runners.size(); ++i) {
        Runner& r = runners[i];
        const double med = median_value(per[i]);
        const double mn = *std::min_element(per[i].begin(), per[i].end());
        const double gops = 2.0 * static_cast<double>(M) * static_cast<double>(N) *
                            static_cast<double>(K) / med;
        const double bw_gbs = static_cast<double>(bytes) / med;
        const double bw_pct = bw_gbs / 51.2 * 100.0;
        const double ai = 2.0 * static_cast<double>(M) * static_cast<double>(N) *
                          static_cast<double>(K) / static_cast<double>(bytes);
        const double rel_pct = (r.name == "official" || official_median <= 0.0)
                                   ? 0.0
                                   : (gops / (2.0 * static_cast<double>(M) *
                                                  static_cast<double>(N) *
                                                  static_cast<double>(K) /
                                                  official_median) -
                                      1.0) *
                                         100.0;
        printf("RESULT {\"session\":\"%s\",\"variant\":\"%s\",\"M\":%lld,\"N\":%lld,"
               "\"K\":%lld,\"dtype\":\"fp32\",\"pass\":%s,\"skipped\":false,"
               "\"iters\":%d,\"warmup\":%d,\"rounds\":%d,\"min_ns\":%.3f,"
               "\"median_ns\":%.3f,\"gops\":%.4f,\"bytes\":%lld,\"bw_gbs\":%.4f,"
               "\"bw_pct\":%.4f,\"ai\":%.4f,\"rel_pct\":%.3f,\"pack_ns\":%.3f,"
               "\"max_abs_scalar\":%.9g,\"max_abs_official\":%.9g,"
               "\"exact_diff_scalar\":%lld,\"exact_diff_official\":%lld,"
               "\"exact_equal_official\":%lld}\n",
               session.c_str(), r.name.c_str(), static_cast<long long>(M),
               static_cast<long long>(N), static_cast<long long>(K),
               r.pass ? "true" : "false", iters, warmup, rounds, mn, med, gops,
               static_cast<long long>(bytes), bw_gbs, bw_pct, ai, rel_pct, r.pack_ns,
               r.scalar_diff.max_abs, r.official_diff.max_abs,
               static_cast<long long>(r.scalar_diff.exact_diff),
               static_cast<long long>(r.official_diff.exact_diff),
               static_cast<long long>(r.official_diff.exact_equal));
        fflush(stdout);
    }

    return 0;
}

int main(int argc, char** argv) {
    std::string session = "s1";
    std::string shapes_arg;
    int large_iters = 30, large_warmup = 5, large_rounds = 5;
    int small_iters = 20000, small_warmup = 10, small_rounds = 7;
    int cpu_arg = -1;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--session") session = need("--session");
        else if (a == "--shapes") shapes_arg = need("--shapes");
        else if (a == "--large-iters") large_iters = std::stoi(need("--large-iters"));
        else if (a == "--large-warmup") large_warmup = std::stoi(need("--large-warmup"));
        else if (a == "--large-rounds") large_rounds = std::stoi(need("--large-rounds"));
        else if (a == "--small-iters") small_iters = std::stoi(need("--small-iters"));
        else if (a == "--small-warmup") small_warmup = std::stoi(need("--small-warmup"));
        else if (a == "--small-rounds") small_rounds = std::stoi(need("--small-rounds"));
        else if (a == "--cpu") cpu_arg = std::stoi(need("--cpu"));
        else {
            fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 1;
        }
    }

    std::vector<Shape> shapes = {
        {784, 512, 128, true},
        {208, 128, 1152, true},
        {1472, 64, 256, true},
        {8, 8, 128, false},
        {8, 64, 64, false},
        {8, 8, 64, false},
        {8, 8, 256, false},
        {16, 8, 128, false},
        {8, 16, 128, false},
        {16, 16, 128, false},
    };

    if (!shapes_arg.empty()) {
        shapes.clear();
        size_t pos = 0;
        while (pos < shapes_arg.size()) {
            const size_t comma = shapes_arg.find(',', pos);
            const std::string tok = shapes_arg.substr(
                pos, comma == std::string::npos ? std::string::npos : comma - pos);
            int64_t M = 0, N = 0, K = 0;
            if (std::sscanf(tok.c_str(), "%lldx%lldx%lld", &M, &N, &K) != 3) {
                fprintf(stderr, "bad shape %s\n", tok.c_str());
                return 1;
            }
            const bool large = (M >= 64 && N >= 64 && K >= 128);
            shapes.push_back({M, N, K, large});
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }

    printf("FINAL_BENCH session=%s shapes=%zu\n", session.c_str(), shapes.size());
    fflush(stdout);
    for (const Shape& s : shapes) {
        const int rc = run_shape(session, s, large_iters, large_warmup, large_rounds,
                                 small_iters, small_warmup, small_rounds, cpu_arg);
        if (rc != 0) return rc;
    }
    return 0;
}
