// 推理管线，逐条对应 src/ocr_lite.py：检测 → 连通域 + 四边距离解码成框 → 裁剪缩放到 48 高 → 识别 → CTC 解码 → 分行。
// 凡是 Python 版里影响结果的细节（取整方式、排序的稳定性、float32 / float64 的位置）这里都照搬。
#ifndef OCR_PIPELINE_HPP
#define OCR_PIPELINE_HPP

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "models.hpp"
#include "nn.hpp"
#include "png.hpp"
#include "resize.hpp"

namespace ocr {

constexpr int H = 48;                    // 识别模型输入高度
constexpr double SHRINK = 0.3;           // 检测“核”相对文字框的收缩比例
constexpr float DIST_UNIT = 8.0f;        // 距离回归的单位（像素）
constexpr double MIN_SCORE = 0.75;       // 核的平均概率低于它的连通域不要
constexpr double EDGE_MIN_CONF = 0.35;   // 行首/行尾字符的最低置信度

struct Box { double x0, y0, x1, y1, score; bool vert; };

struct Item {
    double box[4];
    std::string text;
    double conf = 0, det = 0;
    bool vertical = false;
};

struct Timing {                          // 各阶段耗时（秒），累加
    double det = 0, decode = 0, crop = 0, rec = 0;
    int boxes = 0;
};

namespace detail {

inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

inline long py_round(double v) { return static_cast<long>(std::nearbyint(v)); }        // Python 的 round()：五取偶

inline double round_to(double v, int digits) {                                         // Python 的 round(v, digits)
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, v);
    return std::strtod(buf, nullptr);
}

template <class T>
inline T median(std::vector<T>& v) {      // np.median：偶数个时取中间两个的平均（保持元素类型的精度）
    const std::size_t n = v.size(), m = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(m), v.end());
    T hi = v[m];
    if (n % 2) return hi;
    T lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(m));
    return (lo + hi) / T(2);
}

// 全角 → 半角（同一个符号的两种写法）
inline const std::string& variant(const std::string& ch) {
    static const std::pair<std::string, std::string> MAP[] = {{"（", "("}, {"）", ")"}, {"：", ":"}, {"，", ","}, {"；", ";"}, {"！", "!"}, {"？", "?"}};
    for (const auto& kv : MAP)
        if (kv.first == ch) return kv.second;
    return ch;
}

// str.strip() 之后是否为空：全是 Unicode 空白
inline bool blank(const std::string& s) {
    std::size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        std::uint32_t cp;
        int len;
        if (c < 0x80) { cp = c; len = 1; }
        else if (c < 0xE0) { cp = c & 0x1F; len = 2; }
        else if (c < 0xF0) { cp = c & 0x0F; len = 3; }
        else { cp = c & 0x07; len = 4; }
        for (int k = 1; k < len && i + k < s.size(); ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
        i += len;
        bool ws = (cp >= 9 && cp <= 13) || (cp >= 28 && cp <= 32) || cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
                  cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
        if (!ws) return false;
    }
    return true;
}

inline std::string remove_spaces(const std::string& s) {
    std::string r;
    for (char c : s)
        if (c != ' ') r.push_back(c);
    return r;
}

inline std::size_t count_chars(const std::string& s) {       // 码点个数
    std::size_t n = 0;
    for (char c : s) n += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
    return n;
}

}  // namespace detail

// 检测模型输出 → 文字框。out: [7, h, w]（1/2 分辨率的 logits），只用左上角 hh × ww 的部分。
inline std::vector<Box> decode_boxes(const nn::Tensor& out, int hh, int ww, int W, int Hh, int min_area = 2, double min_score = MIN_SCORE) {
    using detail::median;
    struct Raw { double x0, y0, x1, y1, score; bool vert; double kx0, kx1; };
    std::vector<Raw> boxes;
    std::vector<std::uint8_t> seen(static_cast<std::size_t>(hh) * ww, 0);
    std::vector<int> px, py, stack;
    std::vector<float> d[4], tf;
    std::vector<double> td;
    auto core = [&](int y, int x) { return out.at(0, y, x)[0] > 0.f; };        // sigmoid(v) > 0.5

    for (int sy = 0; sy < hh; ++sy) {
        for (int sx = 0; sx < ww; ++sx) {
            if (seen[static_cast<std::size_t>(sy) * ww + sx] || !core(sy, sx)) continue;
            // 四连通的连通域；按“第一个像素的扫描顺序”编号，与 cv2.connectedComponents 的标号顺序一致
            px.clear();
            py.clear();
            stack.assign(1, sy * ww + sx);
            seen[static_cast<std::size_t>(sy) * ww + sx] = 1;
            int bx = sx, by = sy, bx1 = sx, by1 = sy;
            while (!stack.empty()) {
                int p = stack.back();
                stack.pop_back();
                int y = p / ww, x = p % ww;
                px.push_back(x);
                py.push_back(y);
                bx = std::min(bx, x); bx1 = std::max(bx1, x); by = std::min(by, y); by1 = std::max(by1, y);
                const int ny[4] = {y - 1, y + 1, y, y}, nx[4] = {x, x, x - 1, x + 1};
                for (int k = 0; k < 4; ++k) {
                    if (ny[k] < 0 || ny[k] >= hh || nx[k] < 0 || nx[k] >= ww) continue;
                    std::size_t q = static_cast<std::size_t>(ny[k]) * ww + nx[k];
                    if (!seen[q] && core(ny[k], nx[k])) { seen[q] = 1; stack.push_back(static_cast<int>(q)); }
                }
            }
            const int n = static_cast<int>(px.size()), bw = bx1 - bx + 1, bh = by1 - by + 1;
            if (n < min_area) continue;
            double psum = 0, vsum = 0;
            for (int i = 0; i < n; ++i) {
                psum += 1.f / (1.f + std::exp(-out.at(0, py[i], px[i])[0]));
                vsum += out.at(2, py[i], px[i])[0];
            }
            const double score = static_cast<float>(psum / n);
            if (score < min_score) continue;
            for (int k = 0; k < 4; ++k) {                       // 到 左 上 右 下 四条边的距离
                d[k].resize(n);
                for (int i = 0; i < n; ++i) d[k][i] = DIST_UNIT * std::exp(std::clamp(out.at(3 + k, py[i], px[i])[0], -6.f, 6.f));
            }
            tf.resize(n);
            for (int i = 0; i < n; ++i) tf[i] = d[0][i] + d[2][i];
            double near = median(tf);
            for (int i = 0; i < n; ++i) tf[i] = d[1][i] + d[3][i];
            near = 0.5 * std::min(near, static_cast<double>(median(tf)));
            // 每条边只听靠近它的那些核内像素
            auto edge = [&](int k) {
                td.clear();
                for (int i = 0; i < n; ++i) {
                    const int xs = px[i] - bx, ys = py[i] - by;
                    const double cx = 2.0 * px[i] + 1, cy = 2.0 * py[i] + 1;
                    switch (k) {
                        case 0: if (2 * xs <= near) td.push_back(cx - d[0][i]); break;
                        case 1: if (2 * ys <= near) td.push_back(cy - d[1][i]); break;
                        case 2: if (2 * (bw - 1 - xs) <= near) td.push_back(cx + d[2][i]); break;
                        default: if (2 * (bh - 1 - ys) <= near) td.push_back(cy + d[3][i]); break;
                    }
                }
                return median(td);
            };
            double x0 = edge(0), x1 = edge(2), y0 = edge(1), y1 = edge(3);
            x0 = std::max(0.0, x0); y0 = std::max(0.0, y0); x1 = std::min(static_cast<double>(W), x1); y1 = std::min(static_cast<double>(Hh), y1);
            if (x1 - x0 < 2 || y1 - y0 < 2) continue;
            const bool vert = static_cast<float>(vsum / n) > 0 && (y1 - y0) > 1.3 * (x1 - x0);
            boxes.push_back({x0, y0, x1, y1, score, vert, 2.0 * bx, 2.0 * (bx + bw)});
        }
    }
    // 同一行里左右相邻的两个框不应该重叠：改用核的端点推算相邻的那条边，仍然重叠就取两个核之间的中点
    std::stable_sort(boxes.begin(), boxes.end(), [](const Raw& a, const Raw& b) { return a.kx0 < b.kx0; });
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        Raw& a = boxes[i];
        if (a.vert) continue;
        const double ha = a.y1 - a.y0;
        for (std::size_t j = i + 1; j < boxes.size(); ++j) {
            Raw& b = boxes[j];
            const double hb = b.y1 - b.y0;
            if (b.vert || b.kx0 < a.kx1 || b.x0 >= a.x1 || std::min(a.y1, b.y1) - std::max(a.y0, b.y0) < 0.5 * std::min(ha, hb)) continue;
            a.x1 = std::min(a.x1, a.kx1 + SHRINK * ha);
            b.x0 = std::max(b.x0, b.kx0 - SHRINK * hb);
            if (b.x0 < a.x1) a.x1 = b.x0 = (a.kx1 + b.kx0) / 2;
        }
    }
    // 大面积重叠的两个框只留分数高的
    std::stable_sort(boxes.begin(), boxes.end(), [](const Raw& a, const Raw& b) { return a.score > b.score; });
    std::vector<Box> kept;
    for (const Raw& b : boxes) {
        if (b.x1 - b.x0 < 2) continue;
        const double ab = (b.x1 - b.x0) * (b.y1 - b.y0);
        bool drop = false;
        for (const Box& k : kept) {
            const double inter = std::max(0.0, std::min(b.x1, k.x1) - std::max(b.x0, k.x0)) * std::max(0.0, std::min(b.y1, k.y1) - std::max(b.y0, k.y0));
            if (inter > 0.5 * std::min(ab, (k.x1 - k.x0) * (k.y1 - k.y0))) { drop = true; break; }
        }
        if (!drop) kept.push_back({b.x0, b.y0, b.x1, b.y1, b.score, b.vert});
    }
    return kept;
}

// 把框分成行（纵向中心相差不到半个框高的算同一行），行内从左到右
inline std::vector<std::vector<Item>> group_lines(const std::vector<Item>& items) {
    struct Line { double yc, h; std::vector<Item> items; };
    std::vector<const Item*> order;
    for (const Item& it : items) order.push_back(&it);
    std::stable_sort(order.begin(), order.end(), [](const Item* a, const Item* b) { return (a->box[1] + a->box[3]) / 2 < (b->box[1] + b->box[3]) / 2; });
    std::vector<Line> lines;
    for (const Item* it : order) {
        const double yc = (it->box[1] + it->box[3]) / 2, h = it->box[3] - it->box[1];
        bool placed = false;
        for (Line& l : lines)
            if (std::abs(l.yc - yc) < 0.5 * std::min(l.h, h)) { l.items.push_back(*it); placed = true; break; }
        if (!placed) lines.push_back({yc, h, {*it}});
    }
    std::vector<std::vector<Item>> res;
    for (Line& l : lines) {
        std::stable_sort(l.items.begin(), l.items.end(), [](const Item& a, const Item& b) { return a.box[0] < b.box[0]; });
        res.push_back(std::move(l.items));
    }
    return res;
}

class OCR {
    std::vector<std::string> chars_;
    std::optional<models::DetNet> det_;
    std::optional<models::RecModel> rec_;
    std::optional<nn::ThreadPool> pool_;

public:
    Timing timing;

    OCR(const std::string& model_dir, int threads) {
        {
            std::ifstream f(model_dir + "/charset.txt", std::ios::binary);
            if (!f) throw std::runtime_error("打不开 " + model_dir + "/charset.txt");
            std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()), cur;
            for (char c : all) {
                if (c == '\n') { chars_.push_back(cur); cur.clear(); }
                else if (c != '\r') cur.push_back(c);
            }
            chars_.push_back(cur);
        }
        pool_.emplace(std::max(1, threads));
        // 两个模型文件各自在一个线程里读取和打包
        std::exception_ptr err;
        std::thread t([&] {
            try { rec_.emplace(model_dir + "/rec.onnx", static_cast<int>(chars_.size())); }
            catch (...) { err = std::current_exception(); }
        });
        try { det_.emplace(model_dir + "/det.onnx"); }
        catch (...) { t.join(); throw; }
        t.join();
        if (err) std::rethrow_exception(err);
    }

    // ---- 检测 ----
    // 返回 [7, H/2, W/2] 的 logits（H、W 已补齐到 64 的倍数）
    nn::Tensor det_logits(const img::Image& im) {
        const int S = models::DetNet::STRIDE;
        const int Hp = (im.h + S - 1) / S * S, Wp = (im.w + S - 1) / S * S;
        nn::Tensor x(3, Hp, Wp, 1, &*pool_);
        nn::pfor_rows(&*pool_, Hp, [&](int ya, int yb) {
            for (int y = ya; y < yb; ++y) {
                const std::uint8_t* s = im.row(std::min(y, im.h - 1));      // 右、下两侧复制边缘像素
                float* r = x.at(0, y, 0);
                float* g = x.at(1, y, 0);
                float* b = x.at(2, y, 0);
                for (int xx = 0; xx < im.w; ++xx) {
                    r[xx] = static_cast<float>(s[xx * 3]) / 127.5f - 1.f;
                    g[xx] = static_cast<float>(s[xx * 3 + 1]) / 127.5f - 1.f;
                    b[xx] = static_cast<float>(s[xx * 3 + 2]) / 127.5f - 1.f;
                }
                for (int xx = im.w; xx < Wp; ++xx) { r[xx] = r[im.w - 1]; g[xx] = g[im.w - 1]; b[xx] = b[im.w - 1]; }
            }
        });
        return det_->forward(x, &*pool_);
    }

    // 返回原图坐标下的框。scale > 1 会先放大图像，适合字很小的图。
    std::vector<Box> detect(const img::Image& im, double scale = 1.0) {
        double t0 = detail::now();
        img::Image scaled;
        const img::Image* src = &im;
        if (scale != 1.0) { scaled = img::resize_by_factor(im, scale); src = &scaled; }
        nn::Tensor out = det_logits(*src);
        double t1 = detail::now();
        std::vector<Box> boxes = decode_boxes(out, (src->h + 1) / 2, (src->w + 1) / 2, src->w, src->h);
        for (Box& b : boxes) { b.x0 /= scale; b.y0 /= scale; b.x1 /= scale; b.y1 /= scale; }
        timing.det += t1 - t0;
        timing.decode += detail::now() - t1;
        return boxes;
    }

    // ---- 识别 ----
    // 把一个框裁出来缩放到 48 高；太小的返回空图
    static img::Image crop(const img::Image& im, const Box& b) {
        const double h = b.y1 - b.y0, px = 0.15 * h, py = 0.08 * h;
        const long X0 = std::max(0L, detail::py_round(b.x0 - px)), Y0 = std::max(0L, detail::py_round(b.y0 - py));
        const long X1 = std::min(static_cast<long>(im.w), detail::py_round(b.x1 + px)), Y1 = std::min(static_cast<long>(im.h), detail::py_round(b.y1 + py));
        if (Y1 - Y0 < 2 || X1 - X0 < 2) return {};
        img::Image c = img::crop(im, static_cast<int>(X0), static_cast<int>(Y0), static_cast<int>(X1), static_cast<int>(Y1));
        const long w = std::min(2048L, std::max(16L, detail::py_round(static_cast<double>(c.w) * H / c.h)));
        return img::resize(c, static_cast<int>(w), H, c.h < H ? img::Interp::Cubic : img::Interp::Area);
    }

    // crops: 高 48 的图。返回每张的 (文本, 平均置信度)。
    // Python 版把宽度量化到同一档的行拼成一批；批内各行互不影响，所以这里一行一行算（每行补到它那一档的宽度），多行并行。
    std::vector<std::pair<std::string, double>> recognize(const std::vector<img::Image>& crops, double edge_min = EDGE_MIN_CONF) {
        const double t0 = detail::now();
        std::vector<std::pair<std::string, double>> res(crops.size());
        std::vector<int> order(crops.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return crops[a].w > crops[b].w; });     // 宽的先做，负载更均衡
        nn::pfor(&*pool_, static_cast<int>(order.size()), [&](int oi) { res[order[oi]] = recognize_one(crops[order[oi]], edge_min); });
        timing.rec += detail::now() - t0;
        return res;
    }

    std::pair<std::string, double> recognize_one(const img::Image& c, double edge_min) const {
        const int wq = c.w <= 512 ? (c.w + 31) / 32 * 32 : (c.w + 63) / 64 * 64;
        nn::Tensor x(3, H, wq, 1);
        for (int ch = 0; ch < 3; ++ch)
            for (int y = 0; y < H; ++y) {
                const std::uint8_t* s = c.row(y) + ch;
                float* o = x.at(ch, y, 0);
                for (int xx = 0; xx < c.w; ++xx) o[xx] = static_cast<float>(s[xx * 3]) / 127.5f - 1.f;
                for (int xx = c.w; xx < wq; ++xx) o[xx] = -1.f;          // 右侧补黑
            }
        const nn::Tensor logits = rec_->forward(x);
        const int T = logits.w, C = logits.c;
        // 每个时间步的最大类别，以及它的 softmax 概率
        std::vector<float> best(T), sum(T, 0.f);
        std::vector<int> ids(T, 0);
        {
            const float* p = logits.at(0, 0, 0);
            for (int t = 0; t < T; ++t) best[t] = p[t];
        }
        for (int k = 1; k < C; ++k) {
            const float* p = logits.at(k, 0, 0);
            for (int t = 0; t < T; ++t) {
                const bool gt = p[t] > best[t];
                ids[t] = gt ? k : ids[t];
                best[t] = gt ? p[t] : best[t];
            }
        }
        for (int k = 0; k < C; ++k) {
            const float* p = logits.at(k, 0, 0);
            for (int t = 0; t < T; ++t) sum[t] += nn::exp_approx(p[t] - best[t]);
        }
        // CTC 解码：合并相邻重复，去掉空白
        std::vector<const std::string*> chars;
        std::vector<double> cc;
        int prev = 0, last_t = -99;
        for (int t = 0; t < T; ++t) {
            const int cid = ids[t];
            if (cid != 0) {
                const std::string& ch = chars_[cid - 1];
                const double pr = 1.f / sum[t];
                if (cid == prev) {
                    cc.back() = std::max(cc.back(), pr);
                } else if (!chars.empty() && t - last_t <= 3 && *chars.back() != ch && detail::variant(*chars.back()) == detail::variant(ch)) {
                    // 同一个符号的全角/半角两种写法紧挨着出现：只留把握大的
                    if (pr > cc.back()) { chars.back() = &ch; cc.back() = pr; }
                } else {
                    chars.push_back(&ch);
                    cc.push_back(pr);
                }
                last_t = t;
            }
            prev = cid;
        }
        std::size_t lo = 0, hi = chars.size();
        while (lo < hi && (*chars[lo] == " " || cc[lo] < edge_min)) ++lo;
        while (hi > lo && (*chars[hi - 1] == " " || cc[hi - 1] < edge_min)) --hi;
        std::pair<std::string, double> r;
        double s = 0;
        for (std::size_t i = lo; i < hi; ++i) { r.first += *chars[i]; s += cc[i]; }
        r.second = hi > lo ? s / static_cast<double>(hi - lo) : 0.0;
        return r;
    }

    // 竖排的一列字：按“字数 ≈ 高 ÷ 宽”等分成若干格，每格缩放到 48 高后从左到右拼成一行；n-1、n、n+1 三种切法都试
    std::pair<std::string, double> read_vertical(const img::Image& im, const Box& b) {
        const double t0 = detail::now();
        const double w = b.x1 - b.x0, h = b.y1 - b.y0;
        const long X0 = std::max(0L, detail::py_round(b.x0 - 0.06 * w)), X1 = std::min(static_cast<long>(im.w), detail::py_round(b.x1 + 0.06 * w));
        std::vector<long> ns;
        for (int dlt = -1; dlt <= 1; ++dlt) ns.push_back(std::max(2L, detail::py_round(h / w) + dlt));
        std::sort(ns.begin(), ns.end());
        ns.erase(std::unique(ns.begin(), ns.end()), ns.end());
        std::vector<long> cand_n;
        std::vector<img::Image> cands;
        for (long n : ns) {
            const double ch = h / static_cast<double>(n);
            std::vector<img::Image> cells;
            bool ok = true;
            for (long i = 0; i < n && ok; ++i) {
                const long ya = std::max(0L, detail::py_round(b.y0 + static_cast<double>(i) * ch));
                const long yb = std::min(static_cast<long>(im.h), detail::py_round(b.y0 + static_cast<double>(i + 1) * ch));
                if (yb - ya < 2 || X1 - X0 < 2) { ok = false; break; }
                img::Image c = img::crop(im, static_cast<int>(X0), static_cast<int>(ya), static_cast<int>(X1), static_cast<int>(yb));
                const long cw = std::max(8L, detail::py_round(static_cast<double>(H) * c.w / c.h));
                cells.push_back(img::resize(c, static_cast<int>(cw), H, c.h < H ? img::Interp::Cubic : img::Interp::Area));
            }
            if (!ok) continue;
            img::Image row;
            row.h = H;
            for (const img::Image& c : cells) row.w += c.w;
            row.d.resize(static_cast<std::size_t>(row.w) * H * 3);
            int xo = 0;
            for (const img::Image& c : cells) {
                for (int y = 0; y < H; ++y) std::copy_n(c.row(y), static_cast<std::size_t>(c.w) * 3, row.row(y) + static_cast<std::size_t>(xo) * 3);
                xo += c.w;
            }
            cand_n.push_back(n);
            cands.push_back(std::move(row));
        }
        timing.crop += detail::now() - t0;
        if (cands.empty()) return {"", 0.0};
        const auto res = recognize(cands);
        std::size_t k = 0;
        double best = -1;
        for (std::size_t i = 0; i < cands.size(); ++i) {
            const bool match = detail::count_chars(detail::remove_spaces(res[i].first)) == static_cast<std::size_t>(cand_n[i]);
            const double v = res[i].second * (match ? 1.0 : 0.5);
            if (v > best) { best = v; k = i; }
        }
        return {detail::remove_spaces(res[k].first), res[k].second};
    }

    // ---- 整图 ----
    // 返回按阅读顺序排好的条目。scale: 检测前整体放大的倍数，字很小（<10px）时用 2。
    std::vector<Item> read(const img::Image& im, double scale = 1.0, double min_conf = 0.0) {
        const std::vector<Box> boxes = detect(im, scale);
        timing.boxes += static_cast<int>(boxes.size());
        const double t0 = detail::now();
        std::vector<const Box*> hb(boxes.size(), nullptr);
        std::vector<img::Image> hc(boxes.size());
        nn::pfor(&*pool_, static_cast<int>(boxes.size()), [&](int i) {
            if (boxes[i].vert) return;
            hc[i] = crop(im, boxes[i]);
            if (hc[i].w > 0) hb[i] = &boxes[i];
        });
        std::vector<const Box*> hboxes;
        std::vector<img::Image> crops;
        for (std::size_t i = 0; i < boxes.size(); ++i)
            if (hb[i]) { hboxes.push_back(hb[i]); crops.push_back(std::move(hc[i])); }
        timing.crop += detail::now() - t0;

        std::vector<Item> items;
        auto add = [&](const Box& b, const std::string& text, double conf, bool vertical) {
            if (detail::blank(text) || !(conf >= min_conf)) return;
            Item it;
            it.box[0] = detail::round_to(b.x0, 1); it.box[1] = detail::round_to(b.y0, 1);
            it.box[2] = detail::round_to(b.x1, 1); it.box[3] = detail::round_to(b.y1, 1);
            it.text = text;
            it.conf = detail::round_to(conf, 4);
            it.det = detail::round_to(b.score, 4);
            it.vertical = vertical;
            items.push_back(std::move(it));
        };
        const auto res = recognize(crops);
        for (std::size_t i = 0; i < crops.size(); ++i) add(*hboxes[i], res[i].first, res[i].second, false);
        for (const Box& b : boxes)
            if (b.vert) {
                const auto r = read_vertical(im, b);
                add(b, r.first, r.second, true);
            }
        std::vector<Item> flat;
        for (auto& line : group_lines(items))
            for (Item& it : line) flat.push_back(std::move(it));
        return flat;
    }

    // ---- 局部 ----
    // 只识别原图里 roi = {x0, y0, x1, y1} 这块区域（右、下边界不含），返回的框仍是原图坐标。
    // 等同于先把这块裁出来再整张识别，跨过区域边界的文字只读得到里面的部分。对应 ocr_lite.OCRLite.read(roi=...)。
    std::vector<Item> read(const img::Image& im, const double (&roi)[4], double scale = 1.0, double min_conf = 0.0) {
        auto rnd = [](double v) { return static_cast<long long>(std::floor(v + 0.5)); };
        const int x0 = static_cast<int>(std::max(0LL, rnd(roi[0]))), y0 = static_cast<int>(std::max(0LL, rnd(roi[1])));
        const int x1 = static_cast<int>(std::min<long long>(im.w, rnd(roi[2]))), y1 = static_cast<int>(std::min<long long>(im.h, rnd(roi[3])));
        if (x1 - x0 < 2 || y1 - y0 < 2)
            throw std::runtime_error("roi 与 " + std::to_string(im.w) + "x" + std::to_string(im.h) + " 的图像没有足够的交集");
        img::Image sub;
        sub.w = x1 - x0;
        sub.h = y1 - y0;
        sub.d.resize(static_cast<std::size_t>(sub.w) * sub.h * 3);
        for (int y = 0; y < sub.h; ++y)
            std::copy_n(im.row(y0 + y) + static_cast<std::size_t>(x0) * 3, static_cast<std::size_t>(sub.w) * 3, sub.row(y));
        std::vector<Item> items = read(sub, scale, min_conf);
        for (Item& it : items) {
            it.box[0] = detail::round_to(it.box[0] + x0, 1); it.box[2] = detail::round_to(it.box[2] + x0, 1);
            it.box[1] = detail::round_to(it.box[1] + y0, 1); it.box[3] = detail::round_to(it.box[3] + y0, 1);
        }
        return items;
    }

    static std::string to_text(const std::vector<Item>& items) {
        std::string s;
        bool first_line = true;
        for (const auto& line : group_lines(items)) {
            if (!first_line) s += "\n";
            first_line = false;
            for (std::size_t i = 0; i < line.size(); ++i) {
                if (i) s += "  ";
                s += line[i].text;
            }
        }
        return s;
    }
};

// ---- JSON 输出（格式与 Python 的 json.dumps(..., ensure_ascii=False) 一致） ----
inline std::string json_num(double v) {
    char buf[64];
    auto r = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::fixed);
    std::string s(buf, r.ptr);
    if (s.find('.') == std::string::npos) s += ".0";
    return s;
}

inline std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o += buf;
                } else {
                    o += c;
                }
        }
    }
    return o + "\"";
}

// indent = true 对应 json.dumps(indent=1)；false 是单行
inline std::string to_json(const std::vector<Item>& items, bool indent) {
    if (items.empty()) return "[]";
    const std::string nl1 = indent ? "\n " : "", nl2 = indent ? "\n  " : "", nl3 = indent ? "\n   " : "", sep = indent ? "," : ", ";
    std::string s = "[";
    for (std::size_t i = 0; i < items.size(); ++i) {
        const Item& it = items[i];
        if (i) s += sep;
        s += nl1 + "{" + nl2 + "\"box\": [";
        for (int k = 0; k < 4; ++k) s += (k ? sep : "") + nl3 + json_num(it.box[k]);
        s += nl2 + "]" + sep + nl2 + "\"text\": " + json_str(it.text) + sep + nl2 + "\"conf\": " + json_num(it.conf) + sep + nl2 + "\"det\": " + json_num(it.det);
        if (it.vertical) s += sep + nl2 + "\"vertical\": true";
        s += nl1 + "}";
    }
    return s + (indent ? "\n]" : "]");
}

}  // namespace ocr

#endif
