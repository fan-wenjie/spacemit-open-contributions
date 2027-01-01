// SPDX-License-Identifier: MIT
// bench_p2b_ime2.cc — 自研 IME2 汇编 vs 官方 spe_mmt4d_v2 同进程交错计时。
//
// 口径：fp16 输入、fp32 累加（算子固有语义）；pack 在计时外一次性完成并单独报
// pack_ns；官方经 libspekernel.a 注册表 get_spe_mmt4d_function_v2 调用，吃同一套
// packed A/B；自研 p2b_ime2_wide4 由本文件按官方相同 mi/ni 调度逐 tile 调用。
// 每个 round 内 official/self 背靠背交错，轮次顺序交替，报 median/min 与 GOPS。
//
// 用法: ./p2b_ime2 <M> <N> <K> [--iters I] [--warmup W] [--rounds R] [--cpu 8]
//       [--kernel wide4] [--order mi_outer|ni_outer]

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

static double now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint32_t next_u32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}

static uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (((x >> 23) & 0xffu) == 0xffu) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0));
    if (exp >= 0x1f) return (uint16_t)(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t h = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t)(sign | h);
    }
    uint32_t h = (uint32_t)exp << 10 | (mant >> 13);
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t)(sign | h);
}
static float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) x = sign;
        else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3ffu;
            x = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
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
    ucontext_t* uc = (ucontext_t*)ctx;
    greg_t pc = uc->uc_mcontext.__gregs[REG_PC];
    uint32_t word = 0;
    memcpy(&word, (void*)pc, 4);
    fprintf(stderr, "P2B_SIGILL pc=0x%llx word=0x%08x addr=%p\n",
            (unsigned long long)pc, word, si->si_addr);
    _exit(128 + SIGILL);
}

struct Cfg {
    int64_t M, N, K;
    int iters = 30, warmup = 5, rounds = 5;
    int cpu = 8;
    const char* kernel = "wide4";
    const char* order = "mi_outer";
};

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s M N K [--iters I] [--warmup W] [--rounds R] [--cpu C] "
                        "[--kernel wide4] [--order mi_outer|ni_outer]\n", argv[0]);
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
        else if (!strcmp(argv[i], "--kernel") && i + 1 < argc) cfg.kernel = argv[++i];
        else if (!strcmp(argv[i], "--order") && i + 1 < argc) cfg.order = argv[++i];
    }

    struct sigaction sa{};
    sa.sa_sigaction = sigill_handler;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGILL, &sa, nullptr);

    // 绑核 + march 校验。
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cfg.cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) { perror("sched_setaffinity"); return 2; }
    usleep(50000);
    int cur = sched_getcpu();
    std::vector<SpineCoreInfo> cores;
    if (!SpineCoreInfo::GetSpineCoreInfo(cores) || cores.empty()) {
        printf("ERR GetSpineCoreInfo\n"); return 3;
    }
    uint64_t march = 0;
    unsigned arch_id = 0, vinfo = 0, ime = 0;
    for (auto& c : cores) if ((int)c.core_id == cur) {
        march = c.arch_info.value;
        arch_id = (unsigned)c.arch_info.fields.core_arch_id;
        vinfo = (unsigned)c.arch_info.fields.vector_info;
        ime = (unsigned)c.arch_info.fields.core_ext_info.fields.ime;
    }
    printf("INFO M=%lld N=%lld K=%lld cpu=%d getcpu=%d arch=0x%x vlen=%u ime=0x%x march=0x%llx "
           "kernel=%s order=%s\n",
           (long long)cfg.M, (long long)cfg.N, (long long)cfg.K, cfg.cpu, cur,
           arch_id, vinfo, ime, (unsigned long long)march, cfg.kernel, cfg.order);
    if (cur != 8 || march != 0x2018080a064ULL) {
        printf("ERR NOT_A100 cpu=%d march=0x%llx\n", cur, (unsigned long long)march);
        return 4;
    }

    constexpr int MB = 16, NB = 32, KB = 8;
    const int64_t M = cfg.M, N = cfg.N, K = cfg.K;
    const auto policy_v2 = gemm_select::select_fp16(M, N, K, true);
    printf("POLICY {\"dtype\":\"fp16\",\"M\":%lld,\"N\":%lld,\"K\":%lld,"
           "\"rule\":\"wide4_v1_v2\",\"selected\":\"%s\"}\n",
           static_cast<long long>(M), static_cast<long long>(N),
           static_cast<long long>(K), gemm_select::name(policy_v2.kernel));
    fflush(stdout);
    const int64_t kc = (K + KB - 1) / KB;
    const int64_t mc = (M + MB - 1) / MB;
    const int64_t nc = (N + NB - 1) / NB;
    const int64_t lhs_size = mc * MB * kc * KB;
    const int64_t rhs_size = nc * NB * kc * KB;
    const int64_t out_size = mc * MB * nc * NB;
    const int64_t cs_bytes = nc * NB * (int64_t)sizeof(_spe_fp16_);

    // 计时外：构造 packed A/B（一次性），单独测 pack 时间。
    double pack_ns = 0.0;
    std::vector<_spe_fp16_> A(lhs_size), B(rhs_size);
    {
        double t0 = now_ns();
        for (int64_t i = 0; i < lhs_size; ++i)
            A[i] = make_f16(((int32_t)(next_u32() % 2001u) - 1000) * 0.001f);
        for (int64_t i = 0; i < rhs_size; ++i)
            B[i] = make_f16(((int32_t)(next_u32() % 2001u) - 1000) * 0.001f);
        double t1 = now_ns();
        pack_ns = t1 - t0;
    }

    std::vector<_spe_fp16_> C_off(out_size), C_self(out_size), C_ref(out_size);

    // 官方注册表。
    using L = ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>;
    using R = ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>;
    using O = PackedPtr<_spe_fp16_, Tile2D<1, 1>>;
    auto official_fn = get_spe_mmt4d_function_v2<L, R, O>(march, EPILOGUE_TYPE_NONE);
    if (!official_fn) { printf("ERR official lookup null\n"); return 5; }
    spe_epilogue_params_t<float> epi{};
    std::array<int64_t, 2> lhs_stride = {kc * MB * KB * (int64_t)sizeof(_spe_fp16_),
                                         MB * KB * (int64_t)sizeof(_spe_fp16_)};
    std::array<int64_t, 2> rhs_stride = {kc * NB * KB * (int64_t)sizeof(_spe_fp16_),
                                         NB * KB * (int64_t)sizeof(_spe_fp16_)};
    std::array<int64_t, 2> out_stride = {MB * nc * NB * (int64_t)sizeof(_spe_fp16_),
                                        nc * NB * (int64_t)sizeof(_spe_fp16_)};

    auto call_official = [&](std::vector<_spe_fp16_>& out) {
        official_fn(A.data(), 0, lhs_stride, B.data(), 0, rhs_stride,
                   out.data(), 0, out_stride, M, N, K, 0, 0, &epi);
    };

    // 自研调度（与官方 mi 外/ni 内一致；可选 ni 外仅用于缓存实验）。
    auto call_self = [&](std::vector<_spe_fp16_>& out) {
        auto run_tile = [&](int64_t mi, int64_t ni) {
            int64_t mr = std::min(M - mi, (int64_t)MB);
            int64_t nr = std::min(N - ni, (int64_t)NB);
            const _spe_fp16_* a = A.data() + (mi / MB) * kc * MB * KB;
            const _spe_fp16_* b = B.data() + (ni / NB) * kc * NB * KB;
            _spe_fp16_* dst = out.data() + (mi / MB) * MB * nc * NB;
            int8_t* c = reinterpret_cast<int8_t*>(dst + ni);
            p2b_ime2_wide4((size_t)mr, (size_t)nr, (size_t)kc, a, b, c, (size_t)cs_bytes);
        };
        if (!strcmp(cfg.order, "ni_outer")) {
            for (int64_t ni = 0; ni < N; ni += NB)
                for (int64_t mi = 0; mi < M; mi += MB) run_tile(mi, ni);
        } else {
            for (int64_t mi = 0; mi < M; mi += MB)
                for (int64_t ni = 0; ni < N; ni += NB) run_tile(mi, ni);
        }
    };

    // scalar 参考（fp32 累加 + 最终 fp16 舍入）。
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k)
                acc += f16_to_float(A[a_index(m, k, MB, KB, kc)]) *
                       f16_to_float(B[b_index(n, k, NB, KB, kc)]);
            C_ref[c_index(m, n, MB, NB, nc)] = make_f16(acc);
        }

    // 先对拍：官方、自研。
    std::fill(C_off.begin(), C_off.end(), make_f16(0.0f));
    std::fill(C_self.begin(), C_self.end(), make_f16(0.0f));
    call_official(C_off);
    call_self(C_self);

    double max_abs_self_ref = 0, max_abs_off_ref = 0, max_abs_self_off = 0;
    int64_t bad_self = 0, bad_off = 0, exact_self_off = 0;
    const double atol = 2e-3, rtol = 2e-2;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            int64_t idx = c_index(m, n, MB, NB, nc);
            float rs = f16_to_float(C_ref[idx]);
            float so = f16_to_float(C_self[idx]);
            float oo = f16_to_float(C_off[idx]);
            max_abs_self_ref = std::max(max_abs_self_ref, (double)std::fabs(so - rs));
            max_abs_off_ref = std::max(max_abs_off_ref, (double)std::fabs(oo - rs));
            max_abs_self_off = std::max(max_abs_self_off, (double)std::fabs(so - oo));
            double dr = std::fabs(so - rs);
            if (dr > atol && dr / (std::fabs(rs) + 1e-8) > rtol) ++bad_self;
            double dor = std::fabs(oo - rs);
            if (dor > atol && dor / (std::fabs(rs) + 1e-8) > rtol) ++bad_off;
            uint16_t bs, bo;
            std::memcpy(&bs, &C_self[idx], 2);
            std::memcpy(&bo, &C_off[idx], 2);
            if (bs == bo) ++exact_self_off;
        }
    printf("CHECK self_vs_scalar bad=%lld max_abs=%.6g | off_vs_scalar bad=%lld max_abs=%.6g "
           "| self_vs_official max_abs=%.6g exact_bits=%lld/%lld\n",
           (long long)bad_self, max_abs_self_ref, (long long)bad_off, max_abs_off_ref,
           max_abs_self_off, (long long)exact_self_off, (long long)(M * N));
    bool pass = (bad_self == 0);
    if (!pass) { printf("ERR correctness failed; skip timing\n"); return 6; }

    // 计时：warmup 后每 round 内 official/self 交错，顺序按 round 交替。
    for (int i = 0; i < cfg.warmup; ++i) { call_official(C_off); call_self(C_self); }

    std::vector<double> off_round, self_round;
    for (int r = 0; r < cfg.rounds; ++r) {
        double t0, t1;
        if ((r & 1) == 0) {
            t0 = now_ns();
            for (int i = 0; i < cfg.iters; ++i) call_official(C_off);
            t1 = now_ns();
            off_round.push_back((t1 - t0) / cfg.iters);
            t0 = now_ns();
            for (int i = 0; i < cfg.iters; ++i) call_self(C_self);
            t1 = now_ns();
            self_round.push_back((t1 - t0) / cfg.iters);
        } else {
            t0 = now_ns();
            for (int i = 0; i < cfg.iters; ++i) call_self(C_self);
            t1 = now_ns();
            self_round.push_back((t1 - t0) / cfg.iters);
            t0 = now_ns();
            for (int i = 0; i < cfg.iters; ++i) call_official(C_off);
            t1 = now_ns();
            off_round.push_back((t1 - t0) / cfg.iters);
        }
    }
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    auto mn = [](const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); };
    double off_med = med(off_round), self_med = med(self_round);
    double off_min = mn(off_round), self_min = mn(self_round);
    double gops_off = 2.0 * M * N * K / off_med;
    double gops_self = 2.0 * M * N * K / self_med;
    double speedup = gops_self / gops_off - 1.0;
    int64_t bytes = 2LL * (M * K + K * N + M * N);
    double ai = 2.0 * M * N * K / (double)bytes;

    auto emit = [&](const char* variant, double med_ns, double min_ns, double gops,
                    const std::vector<double>& rounds, double max_abs, int64_t bad,
                    int64_t exact) {
        printf("RESULT {\"variant\":\"%s\",\"kernel\":\"%s\",\"order\":\"%s\",\"M\":%lld,"
               "\"N\":%lld,\"K\":%lld,\"dtype\":\"fp16\",\"epi\":\"none\",\"pass\":true,"
               "\"bad\":%lld,\"max_abs\":%.6g,\"exact_vs_official\":%lld,"
               "\"iters\":%d,\"warmup\":%d,\"rounds\":%d,\"median_ns\":%.3f,"
               "\"min_ns\":%.3f,\"gops\":%.4f,\"bytes\":%lld,\"ai\":%.4f,"
               "\"pack_ns\":%.3f,\"cpu\":%d,\"march\":\"0x%llx\",\"per_round_ns\":[",
               variant, cfg.kernel, cfg.order, (long long)M, (long long)N, (long long)K,
               (long long)bad, max_abs, (long long)exact, cfg.iters, cfg.warmup, cfg.rounds,
               med_ns, min_ns, gops, (long long)bytes, ai, pack_ns, cur,
               (unsigned long long)march);
        for (size_t i = 0; i < rounds.size(); ++i) printf("%s%.3f", i ? "," : "", rounds[i]);
        printf("]}\n");
        fflush(stdout);
    };
    emit("official_ime2_v2", off_med, off_min, gops_off, off_round,
         max_abs_off_ref, bad_off, -1);
    emit("self_wide4", self_med, self_min, gops_self, self_round,
         max_abs_self_ref, bad_self, exact_self_off);
    printf("SPEEDUP {\"M\":%lld,\"N\":%lld,\"K\":%lld,\"official_gops\":%.4f,"
           "\"self_gops\":%.4f,\"rel_pct\":%.3f,\"median_ratio\":%.4f}\n",
           (long long)M, (long long)N, (long long)K, gops_off, gops_self,
           speedup * 100.0, self_med / off_med);
    return 0;
}
