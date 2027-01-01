// SPDX-License-Identifier: MIT
// bench_p2b_ime2_v1.cc — 同进程同轮比较 official / wide4 / V1。
//
// 口径沿用 p2b_ime2 bench：fp16 输入、fp32 累加、fp16 输出；pack 在计时外完成；
// 每轮内三个实现背靠背，轮次顺序反转；先逐位对拍，全部通过后计时。
//
// 用法:
//   ./p2b_ime2_v1 <M> <N> <K> [--iters I] [--warmup W] [--rounds R]
//                 [--cpu 8] [--order mi_outer|ni_outer] [--variants a,b,c]

#include <sched.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "spe_kernel_common_inner.h"
#include "spe_kernel_cxx_v2.h"
#include "kernel_select.h"

using namespace mlir::speir;
using namespace mlir::speir::spekernel;

extern "C" void p2b_ime2_wide4(size_t m, size_t n, size_t kc,
                               const void* a, const void* b, void* c, size_t cs);
extern "C" void p2b_ime2_v1(size_t m, size_t n, size_t kc,
                            const void* a, const void* b, void* c, size_t cs);

using SelfKernelFn = void (*)(size_t, size_t, size_t, const void*, const void*, void*, size_t);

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

static uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = static_cast<int>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (((x >> 23) & 0xffu) == 0xffu)
        return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x200u : 0));
    if (exp >= 0x1f) return static_cast<uint16_t>(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t h = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = static_cast<uint32_t>(exp) << 10 | (mant >> 13);
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

static float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) x = sign;
        else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3ffu;
            x = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 0x1f) {
        x = sign | 0x7f800000u | (mant ? 0x400000u : 0);
    } else {
        x = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

static _spe_fp16_ make_f16(float v) {
    uint16_t b = f32_to_f16_bits(v);
    _spe_fp16_ h;
    std::memcpy(&h, &b, 2);
    return h;
}

static float f16_to_float(_spe_fp16_ v) {
    uint16_t b;
    std::memcpy(&b, &v, 2);
    return f16_bits_to_f32(b);
}

static int64_t a_index(int64_t m, int64_t k, int mb, int kb, int64_t kc) {
    return (m / mb) * kc * mb * kb + (k / kb) * mb * kb + (m % mb) * kb + (k % kb);
}
static int64_t b_index(int64_t n, int64_t k, int nb, int kb, int64_t kc) {
    return (n / nb) * kc * nb * kb + (k / kb) * nb * kb + (n % nb) * kb + (k % kb);
}
static int64_t c_index(int64_t m, int64_t n, int mb, int nb, int64_t nc) {
    return (m / mb) * mb * nc * nb + (m % mb) * nc * nb + (n / nb) * nb + (n % nb);
}

static void sigill_handler(int sig, siginfo_t* si, void* ctx) {
    (void)sig;
    ucontext_t* uc = static_cast<ucontext_t*>(ctx);
    greg_t pc = uc->uc_mcontext.__gregs[REG_PC];
    uint32_t word = 0;
    std::memcpy(&word, reinterpret_cast<void*>(pc), 4);
    fprintf(stderr, "P2B_SIGILL pc=0x%llx word=0x%08x addr=%p\n",
            static_cast<unsigned long long>(pc), word, si->si_addr);
    _exit(128 + SIGILL);
}

struct Cfg {
    int64_t M = 784, N = 512, K = 128;
    int iters = 30, warmup = 5, rounds = 5, cpu = 8;
    std::string order = "mi_outer";
    std::string variants = "official,wide4,v1";
};

struct SelfVariant {
    const char* name;
    const char* json_name;
    SelfKernelFn fn;
    std::vector<_spe_fp16_> out;
    std::vector<double> rounds;
    double median_ns = 0.0;
    double min_ns = 0.0;
    double gops = 0.0;
    int64_t bad_scalar = 0;
    int64_t exact_official = 0;
    double max_abs_scalar = 0.0;
    double max_abs_official = 0.0;
};

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr,
                "usage: %s M N K [--iters I] [--warmup W] [--rounds R] [--cpu C] "
                "[--order mi_outer|ni_outer] [--variants a,b,c]\n", argv[0]);
        return 1;
    }
    Cfg cfg;
    cfg.M = atoll(argv[1]);
    cfg.N = atoll(argv[2]);
    cfg.K = atoll(argv[3]);
    for (int i = 4; i < argc; ++i) {
        if (!strcmp(argv[i], "--iters") && i + 1 < argc) cfg.iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) cfg.warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--rounds") && i + 1 < argc) cfg.rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cfg.cpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--order") && i + 1 < argc) cfg.order = argv[++i];
        else if (!strcmp(argv[i], "--variants") && i + 1 < argc) cfg.variants = argv[++i];
    }

    struct sigaction sa{};
    sa.sa_sigaction = sigill_handler;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGILL, &sa, nullptr);

    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cfg.cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        perror("sched_setaffinity");
        return 2;
    }
    usleep(50000);
    const int cur_cpu = sched_getcpu();

    std::vector<SpineCoreInfo> cores;
    if (!SpineCoreInfo::GetSpineCoreInfo(cores) || cores.empty()) {
        printf("ERR GetSpineCoreInfo\n");
        return 3;
    }
    uint64_t march = 0;
    unsigned arch_id = 0, vinfo = 0, ime = 0;
    for (const auto& c : cores) {
        if (static_cast<int>(c.core_id) == cur_cpu) {
            march = c.arch_info.value;
            arch_id = static_cast<unsigned>(c.arch_info.fields.core_arch_id);
            vinfo = static_cast<unsigned>(c.arch_info.fields.vector_info);
            ime = static_cast<unsigned>(c.arch_info.fields.core_ext_info.fields.ime);
        }
    }
    printf("INFO M=%lld N=%lld K=%lld cpu=%d getcpu=%d arch=0x%x vlen=%u ime=0x%x "
           "march=0x%llx order=%s variants=%s\n",
           static_cast<long long>(cfg.M), static_cast<long long>(cfg.N),
           static_cast<long long>(cfg.K), cfg.cpu, cur_cpu, arch_id, vinfo, ime,
           static_cast<unsigned long long>(march), cfg.order.c_str(), cfg.variants.c_str());
    if (cur_cpu != 8 || march != 0x2018080a064ULL || vinfo != 128 || ime != 2) {
        printf("ERR NOT_A100 cpu=%d march=0x%llx vinfo=%u ime=%u\n",
               cur_cpu, static_cast<unsigned long long>(march), vinfo, ime);
        return 4;
    }

    constexpr int MB = 16, NB = 32, KB = 8;
    const int64_t M = cfg.M, N = cfg.N, K = cfg.K;
    const auto policy_submitted = gemm_select::select_fp16(M, N, K, false);
    const auto policy_with_v2 = gemm_select::select_fp16(M, N, K, true);
    printf("POLICY {\"dtype\":\"fp16\",\"M\":%lld,\"N\":%lld,\"K\":%lld,"
           "\"v2_available\":false,\"selected_submitted\":\"%s\","
           "\"selected_if_v2_available\":\"%s\"}\n",
           static_cast<long long>(M), static_cast<long long>(N),
           static_cast<long long>(K), gemm_select::name(policy_submitted.kernel),
           gemm_select::name(policy_with_v2.kernel));
    fflush(stdout);
    const int64_t kc = (K + KB - 1) / KB;
    const int64_t mc = (M + MB - 1) / MB;
    const int64_t nc = (N + NB - 1) / NB;
    const int64_t lhs_size = mc * MB * kc * KB;
    const int64_t rhs_size = nc * NB * kc * KB;
    const int64_t out_size = mc * MB * nc * NB;
    const int64_t cs_bytes = nc * NB * static_cast<int64_t>(sizeof(_spe_fp16_));
    const int64_t macro_kc = mc * nc * kc;

    double pack_ns = 0.0;
    std::vector<_spe_fp16_> A(lhs_size), B(rhs_size);
    {
        const double t0 = now_ns();
        for (int64_t i = 0; i < lhs_size; ++i) {
            const float v = (static_cast<int32_t>(next_u32() % 2001u) - 1000) * 0.001f;
            A[i] = make_f16(v);
        }
        for (int64_t i = 0; i < rhs_size; ++i) {
            const float v = (static_cast<int32_t>(next_u32() % 2001u) - 1000) * 0.001f;
            B[i] = make_f16(v);
        }
        pack_ns = now_ns() - t0;
    }

    std::vector<_spe_fp16_> C_off(out_size), C_ref(out_size);
    std::vector<SelfVariant> selves;
    if (cfg.variants.find("wide4") != std::string::npos)
        selves.push_back({"wide4", "self_wide4", p2b_ime2_wide4, {}, {}, 0, 0, 0, 0, 0, 0, 0});
    if (cfg.variants.find("v1") != std::string::npos)
        selves.push_back({"v1", "self_v1", p2b_ime2_v1, {}, {}, 0, 0, 0, 0, 0, 0, 0});
    for (auto& v : selves) v.out.assign(out_size, make_f16(0.0f));

    using L = ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>;
    using R = ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>;
    using O = PackedPtr<_spe_fp16_, Tile2D<1, 1>>;
    auto official_fn = get_spe_mmt4d_function_v2<L, R, O>(march, EPILOGUE_TYPE_NONE);
    if (!official_fn) {
        printf("ERR official lookup null\n");
        return 5;
    }
    spe_epilogue_params_t<float> epi{};
    std::array<int64_t, 2> lhs_stride = {
        kc * MB * KB * static_cast<int64_t>(sizeof(_spe_fp16_)),
        MB * KB * static_cast<int64_t>(sizeof(_spe_fp16_))};
    std::array<int64_t, 2> rhs_stride = {
        kc * NB * KB * static_cast<int64_t>(sizeof(_spe_fp16_)),
        NB * KB * static_cast<int64_t>(sizeof(_spe_fp16_))};
    std::array<int64_t, 2> out_stride = {
        MB * nc * NB * static_cast<int64_t>(sizeof(_spe_fp16_)),
        nc * NB * static_cast<int64_t>(sizeof(_spe_fp16_))};

    auto call_official = [&](std::vector<_spe_fp16_>& out) {
        official_fn(A.data(), 0, lhs_stride, B.data(), 0, rhs_stride,
                    out.data(), 0, out_stride, M, N, K, 0, 0, &epi);
    };

    auto run_tile = [&](SelfKernelFn fn, std::vector<_spe_fp16_>& out,
                        int64_t mi, int64_t ni) {
        const int64_t mr = std::min(M - mi, static_cast<int64_t>(MB));
        const int64_t nr = std::min(N - ni, static_cast<int64_t>(NB));
        const _spe_fp16_* a = A.data() + (mi / MB) * kc * MB * KB;
        const _spe_fp16_* b = B.data() + (ni / NB) * kc * NB * KB;
        _spe_fp16_* dst = out.data() + (mi / MB) * MB * nc * NB;
        int8_t* c = reinterpret_cast<int8_t*>(dst + ni);
        fn(static_cast<size_t>(mr), static_cast<size_t>(nr), static_cast<size_t>(kc),
           a, b, c, static_cast<size_t>(cs_bytes));
    };

    auto call_self = [&](SelfVariant& v) {
        if (cfg.order == "ni_outer") {
            for (int64_t ni = 0; ni < N; ni += NB)
                for (int64_t mi = 0; mi < M; mi += MB) run_tile(v.fn, v.out, mi, ni);
        } else {
            for (int64_t mi = 0; mi < M; mi += MB)
                for (int64_t ni = 0; ni < N; ni += NB) run_tile(v.fn, v.out, mi, ni);
        }
    };

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                acc += f16_to_float(A[a_index(m, k, MB, KB, kc)]) *
                       f16_to_float(B[b_index(n, k, NB, KB, kc)]);
            }
            C_ref[c_index(m, n, MB, NB, nc)] = make_f16(acc);
        }
    }

    std::fill(C_off.begin(), C_off.end(), make_f16(0.0f));
    call_official(C_off);
    for (auto& v : selves) {
        std::fill(v.out.begin(), v.out.end(), make_f16(0.0f));
        call_self(v);
    }

    int64_t bad_off = 0;
    double max_abs_off_ref = 0.0;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            const int64_t idx = c_index(m, n, MB, NB, nc);
            const float rs = f16_to_float(C_ref[idx]);
            const float oo = f16_to_float(C_off[idx]);
            max_abs_off_ref = std::max(max_abs_off_ref, static_cast<double>(std::fabs(oo - rs)));
            const double dr = std::fabs(oo - rs);
            if (dr > 2e-3 && dr / (std::fabs(rs) + 1e-8) > 2e-2) ++bad_off;
        }
    }
    printf("CHECK official_vs_scalar bad=%lld max_abs=%.6g\n",
           static_cast<long long>(bad_off), max_abs_off_ref);

    bool all_self_exact = true;
    for (auto& v : selves) {
        v.bad_scalar = 0;
        v.exact_official = 0;
        v.max_abs_scalar = 0.0;
        v.max_abs_official = 0.0;
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                const int64_t idx = c_index(m, n, MB, NB, nc);
                const float rs = f16_to_float(C_ref[idx]);
                const float so = f16_to_float(v.out[idx]);
                const float oo = f16_to_float(C_off[idx]);
                v.max_abs_scalar = std::max(v.max_abs_scalar, static_cast<double>(std::fabs(so - rs)));
                v.max_abs_official = std::max(v.max_abs_official, static_cast<double>(std::fabs(so - oo)));
                const double dr = std::fabs(so - rs);
                if (dr > 2e-3 && dr / (std::fabs(rs) + 1e-8) > 2e-2) ++v.bad_scalar;
                uint16_t bs, bo;
                std::memcpy(&bs, &v.out[idx], 2);
                std::memcpy(&bo, &C_off[idx], 2);
                if (bs == bo) ++v.exact_official;
            }
        }
        const int64_t total = M * N;
        printf("CHECK %s_vs_scalar bad=%lld max_abs=%.6g | %s_vs_official "
               "max_abs=%.6g exact_bits=%lld/%lld\n",
               v.name, static_cast<long long>(v.bad_scalar), v.max_abs_scalar,
               v.name, v.max_abs_official,
               static_cast<long long>(v.exact_official), static_cast<long long>(total));
        if (v.bad_scalar != 0 || v.exact_official != total || v.max_abs_official != 0.0)
            all_self_exact = false;
    }

    if (!all_self_exact) {
        printf("ERR correctness failed; skip timing\n");
        return 6;
    }

    for (int i = 0; i < cfg.warmup; ++i) {
        call_official(C_off);
        for (auto& v : selves) call_self(v);
    }

    std::vector<double> off_round;
    for (int r = 0; r < cfg.rounds; ++r) {
        std::vector<int> order;
        order.push_back(-1);
        for (size_t i = 0; i < selves.size(); ++i) order.push_back(static_cast<int>(i));
        if (r & 1) std::reverse(order.begin(), order.end());

        for (int id : order) {
            const double t0 = now_ns();
            if (id == -1) {
                for (int i = 0; i < cfg.iters; ++i) call_official(C_off);
                off_round.push_back((now_ns() - t0) / cfg.iters);
            } else {
                SelfVariant& v = selves[static_cast<size_t>(id)];
                for (int i = 0; i < cfg.iters; ++i) call_self(v);
                v.rounds.push_back((now_ns() - t0) / cfg.iters);
            }
        }
    }

    const double off_med = median_of(off_round);
    const double off_min = *std::min_element(off_round.begin(), off_round.end());
    const double gops_off = 2.0 * M * N * K / off_med;
    const int64_t bytes = 2LL * (M * K + K * N + M * N);
    const double ai = 2.0 * M * N * K / static_cast<double>(bytes);

    for (auto& v : selves) {
        v.median_ns = median_of(v.rounds);
        v.min_ns = *std::min_element(v.rounds.begin(), v.rounds.end());
        v.gops = 2.0 * M * N * K / v.median_ns;
    }

    auto emit = [&](const char* variant, const char* kernel, double med_ns, double min_ns,
                    double gops, const std::vector<double>& rounds, int64_t bad,
                    double max_abs, int64_t exact, double max_abs_official,
                    double cycles_per_kc) {
        printf("RESULT {\"variant\":\"%s\",\"kernel\":\"%s\",\"order\":\"%s\",\"M\":%lld,"
               "\"N\":%lld,\"K\":%lld,\"dtype\":\"fp16\",\"epi\":\"none\",\"pass\":true,"
               "\"bad\":%lld,\"max_abs\":%.6g,\"max_abs_vs_official\":%.6g,"
               "\"exact_vs_official\":%lld,"
               "\"iters\":%d,\"warmup\":%d,\"rounds\":%d,\"median_ns\":%.3f,"
               "\"min_ns\":%.3f,\"gops\":%.4f,\"bytes\":%lld,\"ai\":%.4f,"
               "\"pack_ns\":%.3f,\"macro_kc\":%lld,\"cycles_per_macro_kc\":%.3f,"
               "\"cpu\":%d,\"march\":\"0x%llx\",\"per_round_ns\":[",
               variant, kernel, cfg.order.c_str(),
               static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K),
               static_cast<long long>(bad), max_abs, max_abs_official,
               static_cast<long long>(exact),
               cfg.iters, cfg.warmup, cfg.rounds, med_ns, min_ns, gops,
               static_cast<long long>(bytes), ai, pack_ns,
               static_cast<long long>(macro_kc), cycles_per_kc, cur_cpu,
               static_cast<unsigned long long>(march));
        for (size_t i = 0; i < rounds.size(); ++i)
            printf("%s%.3f", i ? "," : "", rounds[i]);
        printf("]}\n");
        fflush(stdout);
    };

    emit("official_ime2_v2", "official", off_med, off_min, gops_off, off_round,
         bad_off, max_abs_off_ref, -1, 0.0,
         off_med * 1.8 / static_cast<double>(macro_kc));
    for (const auto& v : selves) {
        emit(v.json_name, v.name, v.median_ns, v.min_ns, v.gops, v.rounds,
             v.bad_scalar, v.max_abs_scalar, v.exact_official, v.max_abs_official,
             v.median_ns * 1.8 / static_cast<double>(macro_kc));
    }

    auto speedup = [&](const char* pair, double base_gops, double cur_gops,
                       double base_ns, double cur_ns) {
        printf("SPEEDUP {\"pair\":\"%s\",\"M\":%lld,\"N\":%lld,\"K\":%lld,"
               "\"base_gops\":%.4f,\"cur_gops\":%.4f,\"rel_pct\":%.3f,"
               "\"median_ratio\":%.4f}\n",
               pair, static_cast<long long>(M), static_cast<long long>(N),
               static_cast<long long>(K), base_gops, cur_gops,
               (cur_gops / base_gops - 1.0) * 100.0, cur_ns / base_ns);
    };
    auto find_self = [&](const char* name) -> const SelfVariant* {
        for (const auto& v : selves)
            if (v.name == name) return &v;
        return nullptr;
    };
    for (const auto& v : selves) {
        std::string pair = std::string(v.name) + "_vs_official";
        speedup(pair.c_str(), gops_off, v.gops, off_med, v.median_ns);
    }
    if (const SelfVariant* wide = find_self("wide4")) {
        if (const SelfVariant* v1 = find_self("v1"))
            speedup("v1_vs_wide4", wide->gops, v1->gops, wide->median_ns, v1->median_ns);
    }
    return 0;
}
