// SPDX-License-Identifier: MIT
// bench_p2b_micro.cc — K3 A100 IME2 fp16 指令周期微基准。
// 用法: ./p2b_micro [--rounds N] [--cpu 8]
// 该板用户态 rdcycle 触发 SIGILL，周期按标称 1.8GHz 由 ns 换算（仅估算）；
// 原始计时为 clock_gettime(CLOCK_MONOTONIC_RAW)。
// march 必须是 A100 0x2018080a064。

#include <sched.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "spe_kernel_common_inner.h"

using namespace mlir::speir;

extern "C" {
void p2b_smt_chain(uint64_t n, const void* a, const void* b);
void p2b_smt_indep8(uint64_t n, const void* a, const void* b);
void p2b_smt_indep16(uint64_t n, const void* a, const void* b);
void p2b_addi_loop(uint64_t n, const void* a, const void* b);
void p2b_load_m1(uint64_t n, const void* a, const void* b);
void p2b_load_m2(uint64_t n, const void* a, const void* b);
void p2b_load_m4(uint64_t n, const void* a, const void* b);
void p2b_load_m8(uint64_t n, const void* a, const void* b);
void p2b_load_ab_m2m4(uint64_t n, const void* a, const void* b);
void p2b_load_ab_m8x4(uint64_t n, const void* a, const void* b);
}

static constexpr double NOMINAL_GHZ = 1.8;

static double now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static void sigill_handler(int sig, siginfo_t* si, void* ctx) {
    (void)sig;
    ucontext_t* uc = (ucontext_t*)ctx;
    greg_t pc = uc->uc_mcontext.__gregs[REG_PC];
    uint32_t word = 0;
    memcpy(&word, (void*)pc, 4);
    fprintf(stderr, "SIGILL pc=0x%llx word=0x%08x addr=%p\n",
            (unsigned long long)pc, word, si->si_addr);
    _exit(128 + SIGILL);
}

struct Case {
    const char* name;
    void (*fn)(uint64_t, const void*, const void*);
    uint64_t n;
    uint64_t bytes_per_iter;  // 0 = 非 load
    uint64_t instr_per_iter;  // 每迭代目标指令数
};

int main(int argc, char** argv) {
    int rounds = 300;
    int cpu_arg = 8;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--rounds") && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cpu_arg = atoi(argv[++i]);
    }

    struct sigaction sa{};
    sa.sa_sigaction = sigill_handler;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGILL, &sa, nullptr);

    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_arg, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        perror("sched_setaffinity");
        return 2;
    }
    usleep(50000);
    int cur = sched_getcpu();

    std::vector<SpineCoreInfo> cores;
    if (!SpineCoreInfo::GetSpineCoreInfo(cores) || cores.empty()) {
        printf("ERR GetSpineCoreInfo\n");
        return 3;
    }
    uint64_t march = 0;
    unsigned arch_id = 0, vinfo = 0, ime = 0;
    for (auto& c : cores) {
        if ((int)c.core_id == cur) {
            march = c.arch_info.value;
            arch_id = (unsigned)c.arch_info.fields.core_arch_id;
            vinfo = (unsigned)c.arch_info.fields.vector_info;
            ime = (unsigned)c.arch_info.fields.core_ext_info.fields.ime;
        }
    }
    printf("INFO cpu=%d sched_getcpu=%d arch_id=0x%x vector=%u ime=0x%x march=0x%llx nominal_ghz=%.2f\n",
           cpu_arg, cur, arch_id, vinfo, ime, (unsigned long long)march, NOMINAL_GHZ);
    if (cur != 8 || march != 0x2018080a064ULL) {
        printf("ERR NOT_A100 cpu=%d march=0x%llx (want cpu8 march=0x2018080a064)\n",
               cur, (unsigned long long)march);
        return 4;
    }

    constexpr size_t BUFSZ = 512 * 1024;
    void* pa = aligned_alloc(64, BUFSZ);
    void* pb = aligned_alloc(64, BUFSZ);
    memset(pa, 0x55, BUFSZ);
    memset(pb, 0xAA, BUFSZ);

    std::vector<Case> cases = {
        {"smt_chain",      p2b_smt_chain,   20000, 0, 1},
        {"smt_indep8",     p2b_smt_indep8,  20000, 0, 8},
        {"smt_indep16",    p2b_smt_indep16, 20000, 0, 16},
        {"addi_baseline",  p2b_addi_loop,   20000, 0, 3},
        {"load_m1_128B",   p2b_load_m1,      2048, 128, 1},
        {"load_m2_256B",   p2b_load_m2,      1024, 256, 1},
        {"load_m4_512B",   p2b_load_m4,       512, 512, 1},
        {"load_m8_1024B",  p2b_load_m8,       256,1024, 1},
        {"load_ab_m2m4",   p2b_load_ab_m2m4,  340, 768, 2},
        {"load_ab_m8x4",   p2b_load_ab_m8x4,   64,4096, 3},
    };

    for (auto& c : cases) {
        for (int w = 0; w < 20; ++w) c.fn(c.n, pa, pb);
    }

    for (auto& c : cases) {
        std::vector<double> ns_per_iter;
        for (int r = 0; r < rounds; ++r) {
            double t0 = now_ns();
            c.fn(c.n, pa, pb);
            double t1 = now_ns();
            ns_per_iter.push_back((t1 - t0) / (double)c.n);
        }
        std::sort(ns_per_iter.begin(), ns_per_iter.end());
        double mn = ns_per_iter[ns_per_iter.size() / 2];
        double min_ns = ns_per_iter.front();
        double cyc_est = mn * NOMINAL_GHZ;  // ns * GHz = cycles
        double per_instr = cyc_est / (double)c.instr_per_iter;
        double bytes_cyc = c.bytes_per_iter ? (double)c.bytes_per_iter / cyc_est : 0.0;
        double gb_s = c.bytes_per_iter ? (double)c.bytes_per_iter / mn : 0.0;
        printf("RESULT {\"name\":\"%s\",\"n\":%llu,\"median_ns_per_iter\":%.4f,"
               "\"min_ns_per_iter\":%.4f,\"cyc_est_1p8ghz\":%.4f,"
               "\"cyc_per_target_instr\":%.4f,\"bytes_per_iter\":%llu,"
               "\"bytes_per_cycle_est\":%.4f,\"gb_s\":%.3f,\"rounds\":%d}\n",
               c.name, (unsigned long long)c.n, mn, min_ns, cyc_est, per_instr,
               (unsigned long long)c.bytes_per_iter, bytes_cyc, gb_s, rounds);
        fflush(stdout);
    }
    free(pa);
    free(pb);
    return 0;
}
