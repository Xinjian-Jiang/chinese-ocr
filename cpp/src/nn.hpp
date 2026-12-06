// 推理用到的全部数值代码：张量、线程池、卷积（8×32 微内核的矩阵乘，微内核本身在 kernel.cpp）、逐元素运算、插值。
// 只用标准 C++20；向量化完全交给编译器（-O3 -march=native），没有任何内建函数或编译器扩展。
#ifndef OCR_NN_HPP
#define OCR_NN_HPP

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace nn {

// ============================================================ 内存 ============================================================
// 64 字节对齐的 float 数组
class AVec {
    float* p_ = nullptr;
    std::size_t n_ = 0;

public:
    AVec() = default;
    explicit AVec(std::size_t n) { reset(n); }
    AVec(const AVec&) = delete;
    AVec& operator=(const AVec&) = delete;
    AVec(AVec&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
    AVec& operator=(AVec&& o) noexcept {
        if (this != &o) { release(); p_ = o.p_; n_ = o.n_; o.p_ = nullptr; o.n_ = 0; }
        return *this;
    }
    ~AVec() { release(); }
    void release() {
        if (p_) ::operator delete(p_, std::align_val_t(64));
        p_ = nullptr;
        n_ = 0;
    }
    void reset(std::size_t n, bool zero = true) {      // 重新分配；zero = false 时由调用者负责在读之前把内容写好
        release();
        if (n == 0) return;
        p_ = static_cast<float*>(::operator new(n * sizeof(float), std::align_val_t(64)));
        if (zero) std::memset(p_, 0, n * sizeof(float));
        n_ = n;
    }
    void ensure(std::size_t n) { if (n_ < n) reset(n); }
    float* data() const { return p_; }
    std::size_t size() const { return n_; }
};

// 特征图缓冲区的回收池：检测模型一层就是几十到几百 MB，反复向系统申请会把时间花在缺页上
class BufPool {
    std::mutex mu_;
    std::vector<AVec> free_;

public:
    // fresh 返回这块内存是不是刚向系统申请的（内容未初始化，调用者要负责清零）
    AVec get(std::size_t n, bool& fresh) {
        fresh = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            std::size_t best = free_.size();
            for (std::size_t i = 0; i < free_.size(); ++i)
                if (free_[i].size() >= n && free_[i].size() <= n + n / 2 + 4096 && (best == free_.size() || free_[i].size() < free_[best].size())) best = i;
            if (best != free_.size()) {
                AVec v = std::move(free_[best]);
                free_[best] = std::move(free_.back());
                free_.pop_back();
                return v;
            }
        }
        fresh = true;
        AVec v;
        v.reset(n, false);
        return v;
    }
    void put(AVec&& v) {
        if (!v.data()) return;
        std::lock_guard<std::mutex> lk(mu_);
        free_.push_back(std::move(v));
    }
    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        free_.clear();
    }
};

inline BufPool& buf_pool() {
    static BufPool p;
    return p;
}

// ============================================================ 线程池 ============================================================
// 标准 C++ 没有绑核的接口，所以用“带状分配”来保住缓存局部性：banded 模式下第 t 个线程先做第 t 段任务
// （各层的任务都按图像从上到下排，于是同一个线程在每一层处理的都是同一条横带，上一层刚写出的数据还在它自己的缓存里），
// 自己那段做完再去帮别的线程。非 banded 模式是所有线程从同一个队列里动态领取。
class ThreadPool {
    struct alignas(64) Range {
        std::atomic<int> next{0};
        int end = 0;
    };
    struct Job {
        std::function<void(int)> fn;
        std::vector<Range> ranges;
        int total = 0;
        std::atomic<int> done{0};
    };
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::shared_ptr<Job> job_;
    std::atomic<std::uint32_t> gen_{0};
    std::atomic<bool> stop_{false};

    static void drain(Job& j, int tid) {
        const int n = static_cast<int>(j.ranges.size());
        for (int k = 0; k < n; ++k) {
            Range& r = j.ranges[(tid + k) % n];
            for (;;) {
                if (r.next.load(std::memory_order_relaxed) >= r.end) break;
                const int i = r.next.fetch_add(1, std::memory_order_relaxed);
                if (i >= r.end) break;
                j.fn(i);
                j.done.fetch_add(1, std::memory_order_release);
            }
        }
    }
    void worker(int tid) {
        std::uint32_t seen = 0;
        for (;;) {
            // 先空转一小会儿再睡：检测模型的层一个接一个，睡下去再唤醒比干等要慢
            for (int spin = 0; spin < 20000 && gen_.load(std::memory_order_acquire) == seen; ++spin)
                if ((spin & 63) == 63) std::this_thread::yield();
            gen_.wait(seen, std::memory_order_acquire);
            seen = gen_.load(std::memory_order_acquire);
            if (stop_.load(std::memory_order_acquire)) return;
            std::shared_ptr<Job> j;
            {
                std::lock_guard<std::mutex> lk(mu_);
                j = job_;
            }
            if (j) drain(*j, tid);
        }
    }

public:
    explicit ThreadPool(int n) {
        for (int i = 1; i < n; ++i) threads_.emplace_back([this, i] { worker(i); });
    }
    ~ThreadPool() {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        gen_.notify_all();
        for (std::thread& t : threads_) t.join();
    }
    int size() const { return static_cast<int>(threads_.size()) + 1; }

    // 执行 fn(0) … fn(count-1)，全部做完才返回
    void run(int count, std::function<void(int)> fn, bool banded) {
        if (count <= 0) return;
        if (count == 1 || threads_.empty()) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        auto j = std::make_shared<Job>();
        j->fn = std::move(fn);
        j->total = count;
        const int nr = banded ? std::min(count, size()) : 1;
        j->ranges = std::vector<Range>(nr);
        for (int r = 0; r < nr; ++r) {
            j->ranges[r].next.store(static_cast<int>(static_cast<long long>(count) * r / nr), std::memory_order_relaxed);
            j->ranges[r].end = static_cast<int>(static_cast<long long>(count) * (r + 1) / nr);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = j;
        }
        gen_.fetch_add(1, std::memory_order_release);
        gen_.notify_all();
        drain(*j, 0);
        for (int spin = 0; j->done.load(std::memory_order_acquire) < count; ++spin)
            if ((spin & 15) == 15) std::this_thread::yield();
    }
};

template <class F>
inline void pfor(ThreadPool* tp, int count, F&& fn, bool banded = false) {
    if (tp && count > 1) tp->run(count, std::function<void(int)>(std::forward<F>(fn)), banded);
    else for (int i = 0; i < count; ++i) fn(i);
}

// 把 [0, n) 的行分成若干段并行处理（带状分配）：fn(起始行, 结束行)
template <class F>
inline void pfor_rows(ThreadPool* tp, int n, F&& fn) {
    const int chunks = tp ? std::min(n, tp->size() * 4) : 1;
    pfor(tp, chunks, [&](int c) { fn(static_cast<int>(static_cast<long long>(n) * c / chunks), static_cast<int>(static_cast<long long>(n) * (c + 1) / chunks)); }, true);
}

// ============================================================ 张量 ============================================================
// [C, H, W] 的特征图，每个通道四周自带 pad 圈零（3×3 卷积直接读，不用另外补边）。
// 实际分配的通道数向上取整到 8，末尾另留 64 个 float，卷积按 8 通道 × 16 像素整块读写时不会越界。
struct Tensor {
    int c = 0, h = 0, w = 0, pad = 0;
    std::ptrdiff_t pitch = 0, plane = 0;     // 行距、通道距（单位：float）
    float* d = nullptr;
    AVec own;                                // 视图（slice）不拥有内存

    Tensor() = default;
    // tp：新申请的内存要先清零（几百 MB 的特征图单线程清零很慢，而且让每个线程清自己那条带，内存页也就分配在它所在的 NUMA 节点上）
    Tensor(int c_, int h_, int w_, int pad_, ThreadPool* tp = nullptr) : c(c_), h(h_), w(w_), pad(pad_) {
        pitch = w + 2 * pad;
        plane = pitch * (h + 2 * pad);
        const int c8 = (c + 7) / 8 * 8;
        bool fresh = false;
        own = buf_pool().get(static_cast<std::size_t>(c8) * plane + 64, fresh);
        d = own.data();
        if (fresh) {
            float* const p = d;
            const std::ptrdiff_t pl = plane, pt = pitch;
            pfor_rows(tp, h + 2 * pad, [=](int y0, int y1) {
                for (int ch = 0; ch < c8; ++ch) std::memset(p + ch * pl + y0 * pt, 0, sizeof(float) * static_cast<std::size_t>(y1 - y0) * pt);
            });
            std::memset(d + static_cast<std::ptrdiff_t>(c8) * plane, 0, sizeof(float) * 64);
        } else if (pad) {
            zero_border();
        }
    }
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    Tensor(Tensor&& o) noexcept { *this = std::move(o); }
    Tensor& operator=(Tensor&& o) noexcept {
        if (this != &o) {
            buf_pool().put(std::move(own));
            c = o.c; h = o.h; w = o.w; pad = o.pad; pitch = o.pitch; plane = o.plane; d = o.d;
            own = std::move(o.own);
            o.d = nullptr;
            o.c = o.h = o.w = 0;
        }
        return *this;
    }
    ~Tensor() { buf_pool().put(std::move(own)); }

    float* at(int ch, int y, int x) const { return d + ch * plane + (y + pad) * pitch + (x + pad); }
    std::size_t flat() const { return static_cast<std::size_t>(c) * plane; }
    bool is_view() const { return own.data() == nullptr; }

    Tensor slice(int c0, int n) const {      // 通道子区间的视图
        Tensor t;
        t.c = n; t.h = h; t.w = w; t.pad = pad; t.pitch = pitch; t.plane = plane;
        t.d = d + c0 * plane;
        return t;
    }
    void zero_border() {
        for (int ch = 0; ch < c; ++ch) {
            float* p = d + ch * plane;
            std::memset(p, 0, sizeof(float) * pad * pitch);
            std::memset(p + (h + pad) * pitch, 0, sizeof(float) * pad * pitch);
            for (int y = 0; y < h; ++y) {
                float* r = p + (y + pad) * pitch;
                for (int k = 0; k < pad; ++k) r[k] = 0.f, r[pad + w + k] = 0.f;
            }
        }
    }
};

// ============================================================ 矩阵乘微内核 ============================================================
// 定义在 kernel.cpp 里（单独一个编译单元）。
// C[8 行 × 32 列] (+)= A[kc × 8] · B[kc × 32]，8 行是 8 个输出通道，32 列是输出图上同一行里连续的 32 个像素。
//   bias != nullptr：从偏置出发（这一层的第一段 K）；否则在 C 原有的值上累加
//   R    != nullptr：最后加上残差；relu：最后做 ReLU
// B 有两种给法：
//   ukernel32 / ukernel16：B 是事先抄好的连续数组 [kc × 32] / [kc × 16]（步长不为 1 的卷积用）
//   *_direct：B 的第 k 行就是输入特征图里 base + koff[k] 开始的 32 / 16 个 float，不用抄（步长为 1 的卷积用）
void ukernel32(int kc, const float* A, const float* B, float* C, std::ptrdiff_t ldc, const float* bias, const float* R, std::ptrdiff_t ldr, bool relu);
void ukernel16(int kc, const float* A, const float* B, float* C, std::ptrdiff_t ldc, const float* bias, const float* R, std::ptrdiff_t ldr, bool relu);
void ukernel32_direct(int kc, const float* A, const float* base, const std::ptrdiff_t* koff, float* C, std::ptrdiff_t ldc, const float* bias, const float* R, std::ptrdiff_t ldr, bool relu);
void ukernel16_direct(int kc, const float* A, const float* base, const std::ptrdiff_t* koff, float* C, std::ptrdiff_t ldc, const float* bias, const float* R, std::ptrdiff_t ldr, bool relu);

// ============================================================ 卷积 ============================================================
// 普通卷积（groups = 1）和全连接层共用。权重在加载时就打包成微内核要的形状：
// 每 8 个输出通道一组，组内按 k = (输入通道, ky, kx) 排列，每个 k 连续放 8 个数。
struct Conv {
    int oc = 0, ic = 0, kh = 1, kw = 1, sh = 1, sw = 1, ph = 0, pw = 0;
    int K = 0, M8 = 0;
    AVec A;                         // [M8][K][8]
    std::vector<float> bias;        // 长度 M8*8

    // W: [oc][ic][kh][kw]（ONNX 的排列），b 可以为空
    void init(int oc_, int ic_, int kh_, int kw_, int sh_, int sw_, int ph_, int pw_, const float* W, const float* b) {
        oc = oc_; ic = ic_; kh = kh_; kw = kw_; sh = sh_; sw = sw_; ph = ph_; pw = pw_;
        K = ic * kh * kw;
        M8 = (oc + 7) / 8;
        A.reset(static_cast<std::size_t>(M8) * K * 8);
        bias.assign(static_cast<std::size_t>(M8) * 8, 0.f);
        float* a = A.data();
        for (int o = 0; o < oc; ++o) {
            const float* w = W + static_cast<std::size_t>(o) * K;
            float* dst = a + static_cast<std::size_t>(o / 8) * K * 8 + (o % 8);
            for (int k = 0; k < K; ++k) dst[static_cast<std::size_t>(k) * 8] = w[k];
            if (b) bias[o] = b[o];
        }
    }
    // 全连接：W 是 [in][out]（ONNX MatMul 的排列）
    void init_linear(int in, int out, const float* W, const float* b) {
        std::vector<float> t(static_cast<std::size_t>(in) * out);
        for (int i = 0; i < in; ++i)
            for (int o = 0; o < out; ++o) t[static_cast<std::size_t>(o) * in + i] = W[static_cast<std::size_t>(i) * out + o];
        init(out, in, 1, 1, 1, 1, 0, 0, t.data(), b);
    }
    int out_h(int h) const { return (h + 2 * ph - kh) / sh + 1; }
    int out_w(int w) const { return (w + 2 * pw - kw) / sw + 1; }
};

// 步长不为 1 的卷积用：把一个小块（width = 32 或 16 个连续的输出像素）在 k ∈ [0, kc) 上的输入抄成连续的 B[kc × width]。
// koff[k] 是第 k 个输入相对 base 的偏移；stride 是横向步长。
inline void pack_panel(float* dst, const float* base, const std::ptrdiff_t* koff, int kc, int width, int stride) {
    if (stride == 2) {
        for (int k = 0; k < kc; ++k) {
            const float* s = base + koff[k];
            float* d = dst + static_cast<std::ptrdiff_t>(k) * width;
            for (int j = 0; j < width; ++j) d[j] = s[2 * j];
        }
    } else {
        for (int k = 0; k < kc; ++k) {
            const float* s = base + koff[k];
            float* d = dst + static_cast<std::ptrdiff_t>(k) * width;
            for (int j = 0; j < width; ++j) d[j] = s[static_cast<std::ptrdiff_t>(j) * stride];
        }
    }
}

constexpr int KC_MAX = 1152;     // K 方向每段的最大长度。实测每调用一次微内核的固定开销（约 30 次迭代）比从二级缓存读数据贵得多，所以段要长
constexpr int KC_1X1 = 1024;     // 1×1 卷积每个 k 来自不同的通道平面，占的缓存行更多，段取短一点
constexpr int NP_MAX = 8;        // 每个任务块里最多几个小块：同一段权重被这些小块轮流使用

// out = [relu](conv(in) [+ res])。out 必须已经按输出尺寸建好（可以是视图）。
//
// 做法是 BLAS 里矩阵乘的那一套（C = A·B，A 是权重，B 的每一列是一个输出像素的全部输入）：
// 输出图的每一行切成 32 像素宽的小块（行尾剩下不超过 16 个像素时用 16 宽的小块），若干个小块组成一个任务块分给线程；
// 每个小块依次被所有输出通道组（每组 8 个）的权重扫一遍，一次“8 个通道 × 32 个像素 × 全部 K”就是一次微内核调用。
// K 超过 KC_MAX 时切成几段分别累加。
// 步长为 1 时 B 不落地，微内核按偏移表直接读输入特征图；步长为 2 时先把输入抄成连续的 B（相当于按需做 im2col）。
inline void conv2d(const Conv& cv, const Tensor& in, Tensor& out, bool relu = false, const Tensor* res = nullptr, ThreadPool* tp = nullptr) {
    const int OH = out.h, OW = out.w;
    if (in.c != cv.ic || out.c != cv.oc || OH != cv.out_h(in.h) || OW != cv.out_w(in.w) || in.pad < cv.ph || in.pad < cv.pw)
        throw std::logic_error("conv2d: 形状不匹配");
    if (out.is_view() && cv.oc % 8 != 0) throw std::logic_error("conv2d: 视图的通道数必须是 8 的倍数");
    const int K = cv.K, kk = cv.kh * cv.kw;
    const int sh = cv.sh, sw = cv.sw, M8 = cv.M8;
    const bool direct = sw == 1;
    const int nfull = OW / 32, rem = OW % 32;
    const int PW = nfull + (rem ? 1 : 0), total = OH * PW;           // 每行的小块数、小块总数
    const int kc_max = (direct && kk == 1) ? KC_1X1 : KC_MAX;
    const int nseg = (K + kc_max - 1) / kc_max, kc0 = (K + nseg - 1) / nseg;
    int NP = NP_MAX;
    if (tp) NP = std::clamp((total + tp->size() * 4 - 1) / (tp->size() * 4), 1, NP_MAX);
    const int nblocks = (total + NP - 1) / NP;
    const float* const Aall = cv.A.data();
    const float* const bias = cv.bias.data();
    const std::ptrdiff_t ldc = out.plane, ldr = res ? res->plane : 0;
    // 第 k 个输入（k 按 输入通道、ky、kx 排）相对“这个输出像素对应的输入窗口左上角”的偏移
    std::vector<std::ptrdiff_t> koff(K);
    for (int k = 0; k < K; ++k) koff[k] = (k / kk) * in.plane + ((k % kk) / cv.kw) * in.pitch + (k % kk) % cv.kw;
    const float* const origin = in.d + (in.pad - cv.ph) * in.pitch + (in.pad - cv.pw);

    auto work = [&, NP](int blk) {
        thread_local AVec scratch;
        float* Bp = nullptr;
        if (!direct) {
            scratch.ensure(static_cast<std::size_t>(NP_MAX) * KC_MAX * 32);
            Bp = scratch.data();
        }
        const int p0 = blk * NP, p1 = std::min(total, p0 + NP);
        for (int k0 = 0; k0 < K; k0 += kc0) {
            const int kc = std::min(kc0, K - k0);
            const bool first = k0 == 0, last = k0 + kc == K;
            const std::ptrdiff_t* const ko = koff.data() + k0;
            for (int p = p0; p < p1; ++p) {
                const int oy = p / PW, pi = p % PW, ox = pi * 32;
                const int width = (pi < nfull || rem > 16) ? 32 : 16, valid = std::min(width, OW - ox);
                const bool whole = valid == width;
                const float* const base = origin + static_cast<std::ptrdiff_t>(oy) * sh * in.pitch + ox * sw;
                const float* const B = Bp + static_cast<std::size_t>(p - p0) * kc0 * 32;
                if (!direct) pack_panel(Bp + static_cast<std::size_t>(p - p0) * kc0 * 32, base, ko, kc, width, sw);
                for (int m = 0; m < M8; ++m) {
                    const float* A = Aall + (static_cast<std::size_t>(m) * K + k0) * 8;
                    const float* b8 = first ? bias + m * 8 : nullptr;
                    float* C = out.at(m * 8, oy, ox);
                    const float* R = (last && res) ? res->at(m * 8, oy, ox) : nullptr;
                    // 行尾不足一整块时在临时块里算，只写回有效的部分
                    float tmp[8 * 32];
                    if (!whole && !first)
                        for (int i = 0; i < 8; ++i)
                            for (int j = 0; j < valid; ++j) tmp[i * 32 + j] = C[i * ldc + j];
                    float* const Cw = whole ? C : tmp;
                    const std::ptrdiff_t ldw = whole ? ldc : 32;
                    const float* const Rw = whole ? R : nullptr;
                    const bool relu_w = whole && last && relu;
                    if (direct) {
                        if (width == 32) ukernel32_direct(kc, A, base, ko, Cw, ldw, b8, Rw, ldr, relu_w);
                        else ukernel16_direct(kc, A, base, ko, Cw, ldw, b8, Rw, ldr, relu_w);
                    } else {
                        if (width == 32) ukernel32(kc, A, B, Cw, ldw, b8, Rw, ldr, relu_w);
                        else ukernel16(kc, A, B, Cw, ldw, b8, Rw, ldr, relu_w);
                    }
                    if (!whole)
                        for (int i = 0; i < 8; ++i)
                            for (int j = 0; j < valid; ++j) {
                                float v = tmp[i * 32 + j];
                                if (R) v += R[i * ldr + j];
                                if (last && relu) v = v > 0.f ? v : 0.f;
                                C[i * ldc + j] = v;
                            }
                }
            }
        }
    };
    pfor(tp, nblocks, work, true);
}

// 逐通道卷积（groups = 通道数），3×3，补边 1，步长 (sh, 1)。in.pad 必须 ≥ 1。W: [c][1][3][3]
struct DwConv {
    int c = 0, sh = 1;
    std::vector<float> w, b;
    void init(int c_, int sh_, const float* W, const float* B) {
        c = c_; sh = sh_;
        w.assign(W, W + static_cast<std::size_t>(c) * 9);
        b.assign(B, B + c);
    }
};
inline void dwconv3x3(const DwConv& cv, const Tensor& in, Tensor& out) {
    if (in.c != cv.c || out.c != cv.c || in.pad < 1 || out.w != in.w || out.h != (in.h - 1) / cv.sh + 1) throw std::logic_error("dwconv3x3: 形状不匹配");
    const int W = out.w;
    for (int ch = 0; ch < cv.c; ++ch) {
        const float* w = &cv.w[static_cast<std::size_t>(ch) * 9];
        const float bias = cv.b[ch];
        for (int oy = 0; oy < out.h; ++oy) {
            float* o = out.at(ch, oy, 0);
            for (int x = 0; x < W; ++x) o[x] = bias;
            for (int ky = 0; ky < 3; ++ky) {
                const float* s = in.at(ch, oy * cv.sh + ky - 1, -1);
                const float w0 = w[ky * 3], w1 = w[ky * 3 + 1], w2 = w[ky * 3 + 2];
                for (int x = 0; x < W; ++x) o[x] += w0 * s[x] + w1 * s[x + 1] + w2 * s[x + 2];
            }
        }
    }
}

// ============================================================ 逐元素运算 ============================================================
// 自己写的 exp / erf：标准库的版本是逐个标量调用，编译器没法向量化
inline float exp_approx(float x) {
    x = std::max(-87.f, std::min(88.f, x));
    const float t = x * 1.44269504088896341f;
    const int e = static_cast<int>(t + (t < 0.f ? -0.5f : 0.5f));
    const float n = static_cast<float>(e);
    float r = std::fma(n, -0.693359375f, x);
    r = std::fma(n, 2.12194440e-4f, r);
    float p = 1.9875691500e-4f;
    p = std::fma(p, r, 1.3981999507e-3f);
    p = std::fma(p, r, 8.3334519073e-3f);
    p = std::fma(p, r, 4.1665795894e-2f);
    p = std::fma(p, r, 1.6666665459e-1f);
    p = std::fma(p, r, 5.0000001201e-1f);
    const float y = std::fma(p, r * r, r) + 1.f;
    return y * std::bit_cast<float>(static_cast<std::uint32_t>(e + 127) << 23);
}

// GELU(x) = x·Φ(x)。erfc 用 Abramowitz–Stegun 7.1.26（绝对误差 1.5e-7）
inline float gelu_scalar(float x) {
    const float z = std::fabs(x) * 0.70710678118654752f;
    const float t = 1.f / (1.f + 0.3275911f * z);
    float p = 1.061405429f;
    p = std::fma(p, t, -1.453152027f);
    p = std::fma(p, t, 1.421413741f);
    p = std::fma(p, t, -0.284496736f);
    p = std::fma(p, t, 0.254829592f);
    const float q = 0.5f * p * t * exp_approx(-z * z);      // = erfc(z) / 2
    const float r = 1.f - q;            // 先把两个候选值都算出来再选：条件分支里有运算的话 g++ 不肯把它变成无分支的向量选择
    const float sel = x < 0.f ? q : r;
    return x * sel;
}

inline void gelu_inplace(Tensor& t) {         // 边上的零仍然是零，所以直接扫整块内存
    float* p = t.d;
    const std::size_t n = t.flat();
    for (std::size_t i = 0; i < n; ++i) p[i] = gelu_scalar(p[i]);
}

inline void add_inplace(Tensor& a, const Tensor& b, ThreadPool* tp = nullptr) {     // a += b（同形状、同补边）
    if (a.c != b.c || a.h != b.h || a.w != b.w || a.pad != b.pad) throw std::logic_error("add_inplace: 形状不匹配");
    pfor_rows(tp, a.h, [&](int y0, int y1) {
        for (int ch = 0; ch < a.c; ++ch) {
            float* p = a.at(ch, y0, 0);
            const float* q = b.at(ch, y0, 0);
            const std::ptrdiff_t n = (y1 - y0 - 1) * a.pitch + a.w;         // 中间夹着的边是 0 + 0，一起加了也无妨
            for (std::ptrdiff_t i = 0; i < n; ++i) p[i] += q[i];
        }
    });
}

// a += 最近邻放大(b)，对应 F.interpolate(mode="nearest")
inline void add_nearest_up(Tensor& a, const Tensor& b, ThreadPool* tp = nullptr) {
    std::vector<int> xi(a.w);
    for (int x = 0; x < a.w; ++x) xi[x] = std::min(b.w - 1, static_cast<int>(static_cast<std::int64_t>(x) * b.w / a.w));
    pfor_rows(tp, a.h, [&](int y0, int y1) {
        for (int ch = 0; ch < a.c; ++ch)
            for (int y = y0; y < y1; ++y) {
                const float* s = b.at(ch, std::min(b.h - 1, static_cast<int>(static_cast<std::int64_t>(y) * b.h / a.h)), 0);
                float* o = a.at(ch, y, 0);
                if (a.w == 2 * b.w) for (int x = 0; x < b.w; ++x) { o[2 * x] += s[x]; o[2 * x + 1] += s[x]; }
                else for (int x = 0; x < a.w; ++x) o[x] += s[xi[x]];
            }
    });
}

// 双线性放大到 dst 的尺寸，对应 F.interpolate(mode="bilinear", align_corners=False)
inline void upsample_bilinear(const Tensor& src, Tensor& dst, ThreadPool* tp = nullptr) {
    if (src.c != dst.c) throw std::logic_error("upsample_bilinear: 通道数不匹配");
    auto taps = [](int in, int out, std::vector<int>& i0, std::vector<int>& i1, std::vector<float>& w0, std::vector<float>& w1) {
        i0.resize(out); i1.resize(out); w0.resize(out); w1.resize(out);
        const float scale = static_cast<float>(in) / static_cast<float>(out);
        for (int o = 0; o < out; ++o) {
            float s = (static_cast<float>(o) + 0.5f) * scale - 0.5f;
            if (s < 0.f) s = 0.f;
            i0[o] = std::min(static_cast<int>(s), in - 1);
            i1[o] = std::min(i0[o] + 1, in - 1);
            w1[o] = s - static_cast<float>(i0[o]);
            w0[o] = 1.f - w1[o];
        }
    };
    std::vector<int> x0, x1, y0s, y1s;
    std::vector<float> wx0, wx1, wy0, wy1;
    taps(src.w, dst.w, x0, x1, wx0, wx1);
    taps(src.h, dst.h, y0s, y1s, wy0, wy1);
    pfor_rows(tp, dst.h, [&](int ya, int yb) {
        std::vector<float> row(src.w);
        for (int ch = 0; ch < dst.c; ++ch)
            for (int y = ya; y < yb; ++y) {
                const float* a = src.at(ch, y0s[y], 0);
                const float* b = src.at(ch, y1s[y], 0);
                const float wa = wy0[y], wb = wy1[y];
                for (int x = 0; x < src.w; ++x) row[x] = wa * a[x] + wb * b[x];
                float* o = dst.at(ch, y, 0);
                const float* r = row.data();
                for (int x = 0; x < dst.w; ++x) o[x] = wx0[x] * r[x0[x]] + wx1[x] * r[x1[x]];
            }
    });
}

// ============================================================ Transformer 用到的几样 ============================================================
// 这里的张量都是 [C][1][T]、不带边：通道在外、序列位置在内，逐位置的循环都能向量化。

// 对每个位置在通道维上做 LayerNorm
inline void layer_norm(const Tensor& x, Tensor& y, const float* gamma, const float* beta, float eps = 1e-5f) {
    const int C = x.c, T = x.w;
    std::vector<float> mean(T, 0.f), var(T, 0.f);
    for (int ch = 0; ch < C; ++ch) {
        const float* p = x.at(ch, 0, 0);
        for (int t = 0; t < T; ++t) mean[t] += p[t];
    }
    const float inv = 1.f / static_cast<float>(C);
    for (int t = 0; t < T; ++t) mean[t] *= inv;
    for (int ch = 0; ch < C; ++ch) {
        const float* p = x.at(ch, 0, 0);
        for (int t = 0; t < T; ++t) { const float dlt = p[t] - mean[t]; var[t] += dlt * dlt; }
    }
    for (int t = 0; t < T; ++t) var[t] = 1.f / std::sqrt(var[t] * inv + eps);
    for (int ch = 0; ch < C; ++ch) {
        const float* p = x.at(ch, 0, 0);
        float* o = y.at(ch, 0, 0);
        const float g = gamma[ch], b = beta[ch];
        for (int t = 0; t < T; ++t) o[t] = (p[t] - mean[t]) * var[t] * g + b;
    }
}

// 一维逐通道卷积（核长 7，补边 3），结果加到 x 上：x += conv1d(x)。W: [C][1][7]
inline void add_dwconv1d_k7(Tensor& x, const float* W, const float* B) {
    const int C = x.c, T = x.w;
    std::vector<float> buf(T + 6);
    for (int ch = 0; ch < C; ++ch) {
        float* p = x.at(ch, 0, 0);
        buf[0] = buf[1] = buf[2] = 0.f;
        for (int t = 0; t < T; ++t) buf[t + 3] = p[t];
        buf[T + 3] = buf[T + 4] = buf[T + 5] = 0.f;
        const float* w = W + ch * 7;
        const float b = B[ch];
        const float* s = buf.data();
        for (int t = 0; t < T; ++t)
            p[t] += b + w[0] * s[t] + w[1] * s[t + 1] + w[2] * s[t + 2] + w[3] * s[t + 3] + w[4] * s[t + 4] + w[5] * s[t + 5] + w[6] * s[t + 6];
    }
}

// 多头自注意力的核心：qkv 是 [3·heads·hd][1][T]（先 q 再 k 再 v，每个里面按头排），输出 [heads·hd][1][T]
inline void attention(const Tensor& qkv, Tensor& out, int heads) {
    const int T = qkv.w, C = out.c, hd = C / heads;
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    // S[j][i] = <k_j, q_i> · scale（j 在外，方便沿 i 向量化）；对每个 i 在 j 上做 softmax
    AVec sbuf(static_cast<std::size_t>(T) * T);
    std::vector<float> mx(T), sum(T);
    float* S = sbuf.data();
    for (int hI = 0; hI < heads; ++hI) {
        const int cq = hI * hd, ck = C + hI * hd, cvv = 2 * C + hI * hd;
        std::memset(S, 0, sizeof(float) * static_cast<std::size_t>(T) * T);
        for (int dd = 0; dd < hd; ++dd) {
            const float* q = qkv.at(cq + dd, 0, 0);
            const float* k = qkv.at(ck + dd, 0, 0);
            for (int j = 0; j < T; ++j) {
                const float kj = k[j] * scale;
                float* s = S + static_cast<std::size_t>(j) * T;
                for (int i = 0; i < T; ++i) s[i] += kj * q[i];
            }
        }
        for (int i = 0; i < T; ++i) mx[i] = S[i], sum[i] = 0.f;
        for (int j = 1; j < T; ++j) {
            const float* s = S + static_cast<std::size_t>(j) * T;
            for (int i = 0; i < T; ++i) mx[i] = s[i] > mx[i] ? s[i] : mx[i];
        }
        for (int j = 0; j < T; ++j) {
            float* s = S + static_cast<std::size_t>(j) * T;
            for (int i = 0; i < T; ++i) { s[i] = exp_approx(s[i] - mx[i]); sum[i] += s[i]; }
        }
        for (int i = 0; i < T; ++i) sum[i] = 1.f / sum[i];
        for (int dd = 0; dd < hd; ++dd) {
            const float* v = qkv.at(cvv + dd, 0, 0);
            float* o = out.at(cq + dd, 0, 0);
            for (int i = 0; i < T; ++i) o[i] = 0.f;
            for (int j = 0; j < T; ++j) {
                const float vj = v[j];
                const float* s = S + static_cast<std::size_t>(j) * T;
                for (int i = 0; i < T; ++i) o[i] += vj * s[i];
            }
            for (int i = 0; i < T; ++i) o[i] *= sum[i];
        }
    }
}

}  // namespace nn

#endif
