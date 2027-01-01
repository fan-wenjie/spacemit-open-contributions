// SPDX-License-Identifier: MIT
// kernel_select.h - K3 A100 GEMM kernel selection policy (header-only, C++17).
//
// Policy = hard feasibility constraints first, then minimum empirical cost.
// The constants below are calibrated against K3 A100 cpu8 (1.8 GHz) board data
// in docs/results/FINAL_BENCH_FP32.md and docs/results/RESULTS_FP16.md; they depend only
// on M/N/K (plus whether packed buffers are cached) and require no profiler.
//
// This header is diagnostic / dispatch-policy code.  The bundled benchmarks
// print POLICY lines but deliberately keep every eligible measured variant in
// the timing runs so existing logs and comparisons stay unchanged.

#pragma once

#include <cstdint>

namespace gemm_select {

inline int64_t ceil_div(int64_t x, int64_t y) {
    return (x + y - 1) / y;
}

// ---------------------------------------------------------------------------
// fp32: official / lm2c / f32_wide4 / f32s_small
// ---------------------------------------------------------------------------

enum class Fp32Kernel {
    kOfficial,
    kLm2c,
    kF32Wide4,
    kF32Small,
};

inline const char* name(Fp32Kernel k) {
    switch (k) {
        case Fp32Kernel::kOfficial: return "official";
        case Fp32Kernel::kLm2c: return "lm2c";
        case Fp32Kernel::kF32Wide4: return "f32_wide4";
        case Fp32Kernel::kF32Small: return "f32s_small";
    }
    return "unknown";
}

struct Fp32Choice {
    Fp32Kernel kernel;
    double cost_ns;
};

// Empirical kernel/pack cost model (nanoseconds) for the calibrated domain
// M%8==0, N%8==0, K%8==0.  `pack_cached` means the packed A/B layout is already
// available when GEMM is called (the benchmark's kernel-only timing metric).
//
//   n32 = ceil(M/8) * ceil(N/32)
//   n64 = ceil(M/8) * ceil(N/64)
//   n8  = ceil(M/8) * ceil(N/8)
//
//   T_official = 19.5 * n32 * K
//   T_lm2c     = 29.0 * n64 * K
//                + (pack_cached ? 0 : 1.21 * N * K)
//   T_f32_wide4= 31.0 * n64 * K
//   T_f32s     = 150 + n8 * (120 + 5.8 * K)
//                + (pack_cached ? 0 : (32*M*K + 4*N*K) / 4.2)
//
// Eligibility:
//   lm2c / f32_wide4 : M%8==0, N%64==0, K%8==0
//   f32s_small       : M%8==0, N%8==0, M<=16, N<=16, K%8==0
//   official         : fallback for the calibrated domain
inline double fp32_cost_ns(Fp32Kernel kernel, int64_t M, int64_t N, int64_t K,
                           bool pack_cached) {
    const double n32 = static_cast<double>(ceil_div(M, 8) * ceil_div(N, 32));
    const double n64 = static_cast<double>(ceil_div(M, 8) * ceil_div(N, 64));
    const double n8 = static_cast<double>(ceil_div(M, 8) * ceil_div(N, 8));
    switch (kernel) {
        case Fp32Kernel::kOfficial:
            return 19.5 * n32 * static_cast<double>(K);
        case Fp32Kernel::kLm2c: {
            double t = 29.0 * n64 * static_cast<double>(K);
            if (!pack_cached) t += 1.21 * static_cast<double>(N) * static_cast<double>(K);
            return t;
        }
        case Fp32Kernel::kF32Wide4:
            return 31.0 * n64 * static_cast<double>(K);
        case Fp32Kernel::kF32Small: {
            double t = 150.0 + n8 * (120.0 + 5.8 * static_cast<double>(K));
            if (!pack_cached) {
                t += (32.0 * static_cast<double>(M) * static_cast<double>(K) +
                      4.0 * static_cast<double>(N) * static_cast<double>(K)) /
                     4.2;
            }
            return t;
        }
    }
    return 0.0;
}

inline Fp32Choice select_fp32(int64_t M, int64_t N, int64_t K, bool pack_cached) {
    if (M <= 0 || N <= 0 || K <= 0 || M % 8 != 0 || N % 8 != 0 || K % 8 != 0) {
        // Outside the calibrated domain: keep the universally available path.
        return {Fp32Kernel::kOfficial, 0.0};
    }

    Fp32Choice best{Fp32Kernel::kOfficial,
                    fp32_cost_ns(Fp32Kernel::kOfficial, M, N, K, pack_cached)};

    const bool wide_eligible = (M % 8 == 0 && N % 64 == 0 && K % 8 == 0);
    if (wide_eligible) {
        const Fp32Choice lm{Fp32Kernel::kLm2c,
                            fp32_cost_ns(Fp32Kernel::kLm2c, M, N, K, pack_cached)};
        if (lm.cost_ns < best.cost_ns) best = lm;

        const Fp32Choice w4{Fp32Kernel::kF32Wide4,
                            fp32_cost_ns(Fp32Kernel::kF32Wide4, M, N, K, pack_cached)};
        if (w4.cost_ns < best.cost_ns) best = w4;
    }

    const bool small_eligible =
        (M <= 16 && N <= 16 && M % 8 == 0 && N % 8 == 0 && K % 8 == 0);
    if (small_eligible) {
        const Fp32Choice fs{Fp32Kernel::kF32Small,
                            fp32_cost_ns(Fp32Kernel::kF32Small, M, N, K, pack_cached)};
        if (fs.cost_ns < best.cost_ns) best = fs;
    }
    return best;
}

// ---------------------------------------------------------------------------
// fp16: wide4 / v1 / v2
// ---------------------------------------------------------------------------
// wide4 and v1 are the kernels included in this submission.  v2 is an
// experimental 16x16 IME2 variant (not shipped in src/kernels); set
// v2_available=true only in an environment that actually links that kernel.
// The rule uses only M/N/K geometry:
//   1) small N padding: nc16==nc32 and waste16<waste32 and K<=128 -> v2;
//   2) narrow large-output/short-K empirical region:
//      M>=512 and N>=256 and K<=256 -> v2;
//   3) small M, N=24..96, K=128 -> wide4;
//   4) K<=64, M>=16, N>=64 -> wide4;
//   5) default -> v1.

enum class Fp16Kernel {
    kWide4,
    kV1,
    kV2,
};

inline const char* name(Fp16Kernel k) {
    switch (k) {
        case Fp16Kernel::kWide4: return "wide4";
        case Fp16Kernel::kV1: return "v1";
        case Fp16Kernel::kV2: return "v2";
    }
    return "unknown";
}

struct Fp16Choice {
    Fp16Kernel kernel;
    bool v2_available;
};

inline Fp16Choice select_fp16(int64_t M, int64_t N, int64_t K, bool v2_available) {
    if (M <= 0 || N <= 0 || K <= 0) return {Fp16Kernel::kV1, v2_available};

    const int64_t nc32 = ceil_div(N, 32);
    const int64_t nc16 = ceil_div(N, 16);
    const int64_t waste32 = nc32 * 32 - N;
    const int64_t waste16 = nc16 * 16 - N;

    if (v2_available) {
        // Same N macro-block count as the 32-column path, fewer wasted cols.
        if (nc16 == nc32 && waste16 < waste32 && K <= 128)
            return {Fp16Kernel::kV2, true};
        // Narrow measured exception: 784x512x128 and 512x256x256 only.
        // N=512 has zero N padding; V2 wins here via short-K scheduling /
        // B double-buffer behaviour, not via the small-N geometry above.
        if (M >= 512 && N >= 256 && K <= 256)
            return {Fp16Kernel::kV2, true};
    }

    if (M <= 8 && K == 128 && N >= 24 && N <= 96)
        return {Fp16Kernel::kWide4, v2_available};
    if (K <= 64 && M >= 16 && N >= 64)
        return {Fp16Kernel::kWide4, v2_available};
    return {Fp16Kernel::kV1, v2_available};
}

}  // namespace gemm_select
