// 8 位 RGB 图的缩放，照着 OpenCV cv::resize 的算法写的（INTER_CUBIC 和 INTER_AREA 两种），
// 为的是裁出来的文字行与 Python 版（cv2.resize）尽量逐像素一致。
#ifndef OCR_RESIZE_HPP
#define OCR_RESIZE_HPP

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

#include "png.hpp"

namespace img {

enum class Interp { Cubic, Area };

namespace detail {

inline int cv_floor(double v) { return static_cast<int>(std::floor(v)); }
inline int cv_ceil(double v) { return static_cast<int>(std::ceil(v)); }
inline int cv_round(double v) { return static_cast<int>(std::nearbyint(v)); }      // 四舍六入五取偶
inline std::uint8_t sat_u8(int v) { return static_cast<std::uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v); }
inline short sat_s16(float v) {
    int r = static_cast<int>(std::nearbyint(v));
    return static_cast<short>(r < -32768 ? -32768 : r > 32767 ? 32767 : r);
}

constexpr int COEF_BITS = 11;
constexpr int COEF_SCALE = 1 << COEF_BITS;

// 三次插值（a = -0.75，边界复制）。cv2 对 8 位图实际走的是 IPP 的浮点实现，所以这里也用浮点先横后纵，最后取整；
// 实测与 cv2 的结果在 170 万个随机像素里只差 14 个（各差 1）。
inline void resize_cubic(const Image& src, Image& dst, double inv_sx, double inv_sy) {
    const int cn = 3, sw = src.w, sh = src.h, dw = dst.w, dh = dst.h;
    auto table = [](int d, double inv, std::vector<int>& ofs, std::vector<double>& co) {
        const double scale = 1.0 / inv, A = -0.75;
        ofs.resize(d);
        co.resize(static_cast<std::size_t>(d) * 4);
        for (int i = 0; i < d; ++i) {
            double f = (i + 0.5) * scale - 0.5;
            int si = cv_floor(f);
            f -= si;
            double* c = &co[static_cast<std::size_t>(i) * 4];
            c[0] = ((A * (f + 1) - 5 * A) * (f + 1) + 8 * A) * (f + 1) - 4 * A;
            c[1] = ((A + 2) * f - (A + 3)) * f * f + 1;
            c[2] = ((A + 2) * (1 - f) - (A + 3)) * (1 - f) * (1 - f) + 1;
            c[3] = 1.0 - c[0] - c[1] - c[2];
            ofs[i] = si;
        }
    };
    std::vector<int> xofs, yofs;
    std::vector<double> xa, ya;
    table(dw, inv_sx, xofs, xa);
    table(dh, inv_sy, yofs, ya);
    std::vector<int> xi(static_cast<std::size_t>(dw) * 4);
    for (int dx = 0; dx < dw; ++dx)
        for (int k = 0; k < 4; ++k) xi[static_cast<std::size_t>(dx) * 4 + k] = std::clamp(xofs[dx] + k - 1, 0, sw - 1) * cn;

    const int width = dw * cn;
    std::vector<std::vector<double>> rows(4, std::vector<double>(width));
    int row_id[4] = {-1, -1, -1, -1};
    auto hresize = [&](int sy, double* D) {
        const std::uint8_t* S = src.row(sy);
        for (int dx = 0; dx < dw; ++dx) {
            const double* a = &xa[static_cast<std::size_t>(dx) * 4];
            const int* ix = &xi[static_cast<std::size_t>(dx) * 4];
            for (int c = 0; c < cn; ++c)
                D[dx * cn + c] = ((S[ix[0] + c] * a[0] + S[ix[1] + c] * a[1]) + S[ix[2] + c] * a[2]) + S[ix[3] + c] * a[3];
        }
    };
    for (int dy = 0; dy < dh; ++dy) {
        const double* b = &ya[static_cast<std::size_t>(dy) * 4];
        int need[4];
        const double* sp[4];
        for (int k = 0; k < 4; ++k) need[k] = std::clamp(yofs[dy] + k - 1, 0, sh - 1);
        for (int k = 0; k < 4; ++k) {
            int slot = -1;
            for (int s = 0; s < 4; ++s)
                if (row_id[s] == need[k]) slot = s;
            if (slot < 0) {
                for (int s = 0; s < 4 && slot < 0; ++s) {
                    bool used = false;
                    for (int j = 0; j < 4; ++j) used = used || row_id[s] == need[j];
                    if (!used) slot = s;
                }
                row_id[slot] = need[k];
                hresize(need[k], rows[slot].data());
            }
            sp[k] = rows[slot].data();
        }
        std::uint8_t* D = dst.row(dy);
        for (int x = 0; x < width; ++x) {
            double v = ((sp[0][x] * b[0] + sp[1][x] * b[1]) + sp[2][x] * b[2]) + sp[3][x] * b[3];
            v = std::nearbyint(v);
            D[x] = static_cast<std::uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v);
        }
    }
}

// INTER_AREA 但有一个方向在放大时，cv2 退化成两点线性插值（定点 ×2048，采样位置按面积模式算）
inline void resize_area_linear(const Image& src, Image& dst, double inv_sx, double inv_sy) {
    const int cn = 3, sw = src.w, sh = src.h, dw = dst.w, dh = dst.h;
    const double scale_x = 1.0 / inv_sx, scale_y = 1.0 / inv_sy;
    std::vector<int> xofs(dw), yofs(dh);
    std::vector<short> alpha(static_cast<std::size_t>(dw) * 2), beta(static_cast<std::size_t>(dh) * 2);
    int xmax = dw;
    auto position = [](int d, double scale, double inv_scale, int& s, float& f) {
        s = cv_floor(d * scale);
        f = static_cast<float>((d + 1) - (s + 1) * inv_scale);
        f = f <= 0 ? 0.f : f - static_cast<float>(cv_floor(f));
    };
    for (int dx = 0; dx < dw; ++dx) {
        int sx;
        float fx;
        position(dx, scale_x, inv_sx, sx, fx);
        if (sx < 0) { fx = 0; sx = 0; }
        if (sx + 1 >= sw) {
            xmax = std::min(xmax, dx);
            if (sx >= sw - 1) { fx = 0; sx = sw - 1; }
        }
        xofs[dx] = sx;
        alpha[static_cast<std::size_t>(dx) * 2] = sat_s16((1.f - fx) * COEF_SCALE);
        alpha[static_cast<std::size_t>(dx) * 2 + 1] = sat_s16(fx * COEF_SCALE);
    }
    for (int dy = 0; dy < dh; ++dy) {
        int sy;
        float fy;
        position(dy, scale_y, inv_sy, sy, fy);
        yofs[dy] = sy;
        beta[static_cast<std::size_t>(dy) * 2] = sat_s16((1.f - fy) * COEF_SCALE);
        beta[static_cast<std::size_t>(dy) * 2 + 1] = sat_s16(fy * COEF_SCALE);
    }
    const int width = dw * cn;
    std::vector<int> r0(width), r1(width);
    auto hresize = [&](int sy, int* D) {
        const std::uint8_t* S = src.row(sy);
        for (int dx = 0; dx < dw; ++dx) {
            const short* a = &alpha[static_cast<std::size_t>(dx) * 2];
            const int sx = xofs[dx];
            for (int c = 0; c < cn; ++c)
                D[dx * cn + c] = dx < xmax ? S[sx * cn + c] * a[0] + S[(sx + 1) * cn + c] * a[1] : S[sx * cn + c] * COEF_SCALE;
        }
    };
    for (int dy = 0; dy < dh; ++dy) {
        const short* b = &beta[static_cast<std::size_t>(dy) * 2];
        hresize(std::clamp(yofs[dy], 0, sh - 1), r0.data());
        hresize(std::clamp(yofs[dy] + 1, 0, sh - 1), r1.data());
        std::uint8_t* D = dst.row(dy);
        for (int x = 0; x < width; ++x)
            D[x] = sat_u8((((b[0] * (r0[x] >> 4)) >> 16) + ((b[1] * (r1[x] >> 4)) >> 16) + 2) >> 2);
    }
}

struct AreaTab { int di, si; float alpha; };

inline std::vector<AreaTab> area_tab(int ssize, int dsize, double scale) {
    std::vector<AreaTab> tab;
    tab.reserve(static_cast<std::size_t>(ssize) * 2 + 2);
    for (int dx = 0; dx < dsize; ++dx) {
        double fsx1 = dx * scale, fsx2 = fsx1 + scale;
        double cell = std::min(scale, ssize - fsx1);
        int sx1 = cv_ceil(fsx1), sx2 = cv_floor(fsx2);
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);
        if (sx1 - fsx1 > 1e-3) tab.push_back({dx, sx1 - 1, static_cast<float>((sx1 - fsx1) / cell)});
        for (int sx = sx1; sx < sx2; ++sx) tab.push_back({dx, sx, static_cast<float>(1.0 / cell)});
        if (fsx2 - sx2 > 1e-3) tab.push_back({dx, sx2, static_cast<float>(std::min(std::min(fsx2 - sx2, 1.), cell) / cell)});
    }
    return tab;
}

inline void resize_area(const Image& src, Image& dst, double inv_sx, double inv_sy) {
    const int cn = 3, sw = src.w, sh = src.h, dw = dst.w, dh = dst.h;
    const double scale_x = 1.0 / inv_sx, scale_y = 1.0 / inv_sy;
    const int ix = cv_round(scale_x), iy = cv_round(scale_y);
    if (std::abs(scale_x - ix) < DBL_EPSILON && std::abs(scale_y - iy) < DBL_EPSILON) {
        // 整数倍缩小：块内求和取平均
        const int area = ix * iy;
        const float scale = 1.f / static_cast<float>(area);
        const int dwv = std::min(dw, sw / ix);
        for (int dy = 0; dy < dh; ++dy) {
            std::uint8_t* D = dst.row(dy);
            const int sy0 = dy * iy;
            if (sy0 >= sh) { std::fill(D, D + dw * cn, std::uint8_t(0)); continue; }
            const int rows = std::min(iy, sh - sy0);
            for (int dx = 0; dx < dw; ++dx) {
                const int sx0 = dx * ix;
                const int cols = dx < dwv ? ix : std::max(0, std::min(ix, sw - sx0));
                for (int c = 0; c < cn; ++c) {
                    int sum = 0;
                    for (int yy = 0; yy < rows; ++yy) {
                        const std::uint8_t* S = src.row(sy0 + yy) + sx0 * cn + c;
                        for (int xx = 0; xx < cols; ++xx) sum += S[xx * cn];
                    }
                    if (rows == iy && cols == ix) {
                        if (ix == 2 && iy == 2) D[dx * cn + c] = static_cast<std::uint8_t>((sum + 2) >> 2);
                        else D[dx * cn + c] = sat_u8(cv_round(static_cast<float>(sum) * scale));
                    } else {
                        int cnt = rows * cols;
                        D[dx * cn + c] = cnt ? sat_u8(cv_round(static_cast<float>(sum) / static_cast<float>(cnt))) : std::uint8_t(0);
                    }
                }
            }
        }
        return;
    }
    const std::vector<AreaTab> xtab = area_tab(sw, dw, scale_x), ytab = area_tab(sh, dh, scale_y);
    const int width = dw * cn;
    std::vector<float> buf(width), sum(width, 0.f);
    int prev_dy = ytab.empty() ? 0 : ytab[0].di;
    auto flush = [&](int dy) {
        std::uint8_t* D = dst.row(dy);
        for (int x = 0; x < width; ++x) D[x] = sat_u8(cv_round(sum[x]));
    };
    for (const AreaTab& yt : ytab) {
        const std::uint8_t* S = src.row(yt.si);
        std::fill(buf.begin(), buf.end(), 0.f);
        for (const AreaTab& xt : xtab) {
            const std::uint8_t* p = S + xt.si * cn;
            float* q = &buf[static_cast<std::size_t>(xt.di) * cn];
            float t0 = q[0] + p[0] * xt.alpha, t1 = q[1] + p[1] * xt.alpha, t2 = q[2] + p[2] * xt.alpha;
            q[0] = t0; q[1] = t1; q[2] = t2;
        }
        if (yt.di != prev_dy) {
            flush(prev_dy);
            for (int x = 0; x < width; ++x) sum[x] = yt.alpha * buf[x];
            prev_dy = yt.di;
        } else {
            for (int x = 0; x < width; ++x) sum[x] += yt.alpha * buf[x];
        }
    }
    if (!ytab.empty()) flush(prev_dy);
}

}  // namespace detail

// 等价于 cv2.resize(src, (dw, dh), interpolation=...)
inline Image resize(const Image& src, int dw, int dh, Interp interp) {
    Image dst;
    dst.w = dw;
    dst.h = dh;
    dst.d.resize(static_cast<std::size_t>(dw) * dh * 3);
    const double inv_sx = static_cast<double>(dw) / src.w, inv_sy = static_cast<double>(dh) / src.h;
    if (interp == Interp::Cubic) detail::resize_cubic(src, dst, inv_sx, inv_sy);
    else if (1.0 / inv_sx >= 1 && 1.0 / inv_sy >= 1) detail::resize_area(src, dst, inv_sx, inv_sy);
    else detail::resize_area_linear(src, dst, inv_sx, inv_sy);
    return dst;
}

// 等价于 cv2.resize(src, None, fx=f, fy=f, interpolation=CUBIC if f > 1 else AREA)
inline Image resize_by_factor(const Image& src, double f) {
    Image dst;
    dst.w = detail::cv_round(src.w * f);
    dst.h = detail::cv_round(src.h * f);
    dst.d.resize(static_cast<std::size_t>(dst.w) * dst.h * 3);
    if (f > 1) detail::resize_cubic(src, dst, f, f);
    else detail::resize_area(src, dst, f, f);
    return dst;
}

inline Image crop(const Image& src, int x0, int y0, int x1, int y1) {
    Image c;
    c.w = x1 - x0;
    c.h = y1 - y0;
    c.d.resize(static_cast<std::size_t>(c.w) * c.h * 3);
    for (int y = 0; y < c.h; ++y) std::copy_n(src.row(y0 + y) + static_cast<std::size_t>(x0) * 3, static_cast<std::size_t>(c.w) * 3, c.row(y));
    return c;
}

}  // namespace img

#endif
