// 矩阵乘微内核：整个程序九成的时间花在这几个函数里。
//
//   C[8 行 × 32 列] (+)= A[kc × 8] · B[kc × 32]
//
// 8 行是 8 个输出通道，32 列是输出图上同一行里连续的 32 个像素，k 遍历 (输入通道, ky, kx)。
//
// 写法上的讲究（只用标准 C++，不用任何内建函数）：
//   - 累加器是 16 个“装着 16 个 float 的小结构体”局部变量，所有操作都是次数为常数 16 的小循环。
//     编译器会把每个小循环变成一条 512 位指令，并把这些累加器放进寄存器（g++ 13 和 clang 18 实测单核约 340 GFLOPS）。
//   - 乘加明确写成 std::fma，不依赖编译器的浮点合并选项。
//   - 基本操作用宏而不是内联函数：函数一多，g++ 的内联限额会让一部分调用留下来，累加器就被赶回内存，速度掉一半。
//   - 单独放在一个编译单元里，不让它被内联进卷积那个大函数。
#include <cmath>
#include <cstddef>

#include "nn.hpp"

namespace nn {

namespace {
struct V16 { float v[16]; };
}  // namespace

#define OCR_LD(r, p) for (int j_ = 0; j_ < 16; ++j_) (r).v[j_] = (p)[j_]
#define OCR_ST(p, r) for (int j_ = 0; j_ < 16; ++j_) (p)[j_] = (r).v[j_]
#define OCR_SET(r, x) for (int j_ = 0; j_ < 16; ++j_) (r).v[j_] = (x)
#define OCR_ADD(r, p) for (int j_ = 0; j_ < 16; ++j_) (r).v[j_] += (p)[j_]
#define OCR_MAX0(r) for (int j_ = 0; j_ < 16; ++j_) (r).v[j_] = (r).v[j_] > 0.f ? (r).v[j_] : 0.f
#define OCR_FMA(r, a, b) for (int j_ = 0; j_ < 16; ++j_) (r).v[j_] = std::fma((a), (b).v[j_], (r).v[j_])
#define OCR_ROWS(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

// ---- 32 列：c0…c7 是左边 16 列，d0…d7 是右边 16 列 ----
#define OCR32_BIAS(i) OCR_SET(c##i, bias[i]); OCR_SET(d##i, bias[i]);
#define OCR32_LOAD(i) OCR_LD(c##i, C + (i) * ldc); OCR_LD(d##i, C + (i) * ldc + 16);
#define OCR32_STEP(i) { const float av_ = a[i]; OCR_FMA(c##i, av_, b0); OCR_FMA(d##i, av_, b1); }
#define OCR32_RES(i) OCR_ADD(c##i, R + (i) * ldr); OCR_ADD(d##i, R + (i) * ldr + 16);
#define OCR32_RELU(i) OCR_MAX0(c##i); OCR_MAX0(d##i);
#define OCR32_STORE(i) OCR_ST(C + (i) * ldc, c##i); OCR_ST(C + (i) * ldc + 16, d##i);
// BROW：第 p 行 B 的地址
#define OCR32_BODY(BROW)                                                        \
    V16 c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7, b0, b1; \
    if (bias) { OCR_ROWS(OCR32_BIAS) } else { OCR_ROWS(OCR32_LOAD) }            \
    for (int p = 0; p < kc; ++p) {                                              \
        const float* brow_ = (BROW);                                            \
        OCR_LD(b0, brow_);                                                      \
        OCR_LD(b1, brow_ + 16);                                                 \
        const float* a = A + p * 8;                                             \
        OCR_ROWS(OCR32_STEP)                                                    \
    }                                                                           \
    if (R) { OCR_ROWS(OCR32_RES) }                                              \
    if (relu) { OCR_ROWS(OCR32_RELU) }                                          \
    OCR_ROWS(OCR32_STORE)

// ---- 16 列 ----
#define OCR16_BIAS(i) OCR_SET(c##i, bias[i]);
#define OCR16_LOAD(i) OCR_LD(c##i, C + (i) * ldc);
#define OCR16_STEP(i) OCR_FMA(c##i, a[i], b0);
#define OCR16_RES(i) OCR_ADD(c##i, R + (i) * ldr);
#define OCR16_RELU(i) OCR_MAX0(c##i);
#define OCR16_STORE(i) OCR_ST(C + (i) * ldc, c##i);
#define OCR16_BODY(BROW)                                             \
    V16 c0, c1, c2, c3, c4, c5, c6, c7, b0;                          \
    if (bias) { OCR_ROWS(OCR16_BIAS) } else { OCR_ROWS(OCR16_LOAD) } \
    for (int p = 0; p < kc; ++p) {                                   \
        OCR_LD(b0, (BROW));                                          \
        const float* a = A + p * 8;                                  \
        OCR_ROWS(OCR16_STEP)                                         \
    }                                                                \
    if (R) { OCR_ROWS(OCR16_RES) }                                   \
    if (relu) { OCR_ROWS(OCR16_RELU) }                               \
    OCR_ROWS(OCR16_STORE)

void ukernel32(int kc, const float* A, const float* B, float* C, std::ptrdiff_t ldc, const float* bias, const float* R, std::ptrdiff_t ldr, bool relu) {
    OCR32_BODY(B + p * 32)
}
void ukernel16(int kc, const float* A, const float* B, float* C, std::ptrdiff_t ldc, const float* bias, const float* R, std::ptrdiff_t ldr, bool relu) {
    OCR16_BODY(B + p * 16)
}
void ukernel32_direct(int kc, const float* A, const float* base, const std::ptrdiff_t* koff, float* C, std::ptrdiff_t ldc, const float* bias, const float* R, std::ptrdiff_t ldr, bool relu) {
    OCR32_BODY(base + koff[p])
}
void ukernel16_direct(int kc, const float* A, const float* base, const std::ptrdiff_t* koff, float* C, std::ptrdiff_t ldc, const float* bias, const float* R, std::ptrdiff_t ldr, bool relu) {
    OCR16_BODY(base + koff[p])
}

}  // namespace nn
