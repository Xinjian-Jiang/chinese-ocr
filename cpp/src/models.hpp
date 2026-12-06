// 两个网络的前向计算，结构写死：
//   DetNet   (src/det_model.py)：dims = 32/64/128/256/384/256，depths = 2/3/6/3/1，neck = 128，head = 48
//   RecModel (src/rec_model.py)：dims = 96/192/320，depths = 3/6/3，3 层 Transformer，5 个头，mlp_ratio = 3
// 权重来自 det.onnx / rec.onnx（BatchNorm 在导出时已经并进卷积）。
#ifndef OCR_MODELS_HPP
#define OCR_MODELS_HPP

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

#include "nn.hpp"
#include "onnx.hpp"

namespace models {

using nn::Conv;
using nn::Tensor;
using nn::ThreadPool;

// 按顺序从 ONNX 里取权重，同时核对形状
class Taker {
    const onnx::Weights& w_;
    std::size_t ci_ = 0, li_ = 0, ni_ = 0;
    std::string what_;

    [[noreturn]] void fail(const std::string& msg) const { throw std::runtime_error(what_ + ": " + msg + "（模型文件与程序里写死的结构不一致）"); }

public:
    Taker(const onnx::Weights& w, std::string what) : w_(w), what_(std::move(what)) {}

    const onnx::Weights::ConvW& raw_conv(std::vector<std::int64_t> dims) {
        if (ci_ >= w_.convs.size()) fail("卷积层数量不够");
        const onnx::Weights::ConvW& c = w_.convs[ci_++];
        if (c.w->dims != dims) fail("第 " + std::to_string(ci_) + " 个卷积的形状不对");
        if (!c.b || c.b->data.size() != static_cast<std::size_t>(dims[0])) fail("第 " + std::to_string(ci_) + " 个卷积缺少偏置");
        return c;
    }
    void conv(Conv& cv, int oc, int ic, int kh, int kw, int sh, int sw, int ph, int pw) {
        const onnx::Weights::ConvW& c = raw_conv({oc, ic, kh, kw});
        cv.init(oc, ic, kh, kw, sh, sw, ph, pw, c.w->data.data(), c.b->data.data());
    }
    void conv(Conv& cv, int oc, int ic, int k, int s) { conv(cv, oc, ic, k, k, s, s, k / 2, k / 2); }
    void linear(Conv& cv, int in, int out) {
        if (li_ >= w_.linears.size()) fail("全连接层数量不够");
        const onnx::Weights::LinearW& l = w_.linears[li_++];
        if (l.w->dims != std::vector<std::int64_t>{in, out} || !l.b || l.b->data.size() != static_cast<std::size_t>(out)) fail("第 " + std::to_string(li_) + " 个全连接层的形状不对");
        cv.init_linear(in, out, l.w->data.data(), l.b->data.data());
    }
    void norm(std::vector<float>& g, std::vector<float>& b, int dim) {
        if (ni_ >= w_.norms.size()) fail("LayerNorm 数量不够");
        const onnx::Weights::NormW& n = w_.norms[ni_++];
        if (!n.g || !n.b || n.g->data.size() != static_cast<std::size_t>(dim) || n.b->data.size() != static_cast<std::size_t>(dim)) fail("LayerNorm 的形状不对");
        g = n.g->data;
        b = n.b->data;
    }
    void finish() const {
        if (ci_ != w_.convs.size() || li_ != w_.linears.size() || ni_ != w_.norms.size()) fail("模型里还有没用到的层");
    }
};

// ============================================================ 检测 ============================================================
class DetNet {
    static constexpr int DIMS[6] = {32, 64, 128, 256, 384, 256};
    static constexpr int DEPTHS[5] = {2, 3, 6, 3, 1};
    static constexpr int NECK = 128, HEAD = 48;

    struct Stage { Conv down; std::vector<std::array<Conv, 2>> blocks; };
    Conv stem_[2];
    Stage stages_[5];
    Conv lat_[5], td_[4], bu_down_[3], bu_[3], merge_, up_, fuse_[2], out_;

public:
    static constexpr int STRIDE = 64;        // 输入的高宽要补齐到它的整数倍
    static constexpr int N_OUT = 7;

    explicit DetNet(const std::string& path) {
        const onnx::Weights w = onnx::load(path);
        Taker t(w, "det.onnx");
        t.conv(stem_[0], DIMS[0], 3, 3, 2);
        t.conv(stem_[1], DIMS[0], DIMS[0], 3, 1);
        for (int i = 0; i < 5; ++i) {
            const int c = DIMS[i + 1];
            t.conv(stages_[i].down, c, DIMS[i], 3, 2);
            stages_[i].blocks = std::vector<std::array<Conv, 2>>(DEPTHS[i]);
            for (auto& b : stages_[i].blocks) {
                t.conv(b[0], c, c, 3, 1);
                t.conv(b[1], c, c, 3, 1);
            }
        }
        for (int i = 0; i < 5; ++i) t.conv(lat_[i], NECK, DIMS[i + 1], 1, 1);
        for (int i = 3; i >= 0; --i) t.conv(td_[i], NECK, NECK, 3, 1);
        for (int i = 0; i < 3; ++i) {
            t.conv(bu_down_[i], NECK, NECK, 3, 2);
            t.conv(bu_[i], NECK, NECK, 3, 1);
        }
        t.conv(merge_, NECK, NECK * 4, 3, 1);
        t.conv(up_, HEAD, NECK, 1, 1);
        t.conv(fuse_[0], HEAD, HEAD + DIMS[0], 3, 1);
        t.conv(fuse_[1], HEAD, HEAD, 3, 1);
        t.conv(out_, N_OUT, HEAD, 1, 1);
        t.finish();
    }

    // x: [3, H, W]（带 1 圈零边，H、W 是 64 的倍数，像素已归一化到 [-1, 1]）→ [7, H/2, W/2] 的 logits
    Tensor forward(const Tensor& x, ThreadPool* tp) const {
        if (x.h % STRIDE || x.w % STRIDE) throw std::logic_error("DetNet: 输入尺寸必须是 64 的倍数");
        const int H2 = x.h / 2, W2 = x.w / 2, H4 = x.h / 4, W4 = x.w / 4;
        Tensor cat2(HEAD + DIMS[0], H2, W2, 1, tp);              // fuse 的输入：[放大后的 neck 特征 48 | c0 32]，各自直接写进去
        Tensor c0 = cat2.slice(HEAD, DIMS[0]);
        {
            Tensor s(DIMS[0], H2, W2, 1, tp);
            nn::conv2d(stem_[0], x, s, true, nullptr, tp);
            nn::conv2d(stem_[1], s, c0, true, nullptr, tp);
        }
        Tensor cs[5];
        for (int i = 0; i < 5; ++i) {
            const Tensor& in = i == 0 ? c0 : cs[i - 1];
            const int c = DIMS[i + 1];
            Tensor cur(c, in.h / 2, in.w / 2, 1, tp);
            nn::conv2d(stages_[i].down, in, cur, true, nullptr, tp);
            for (const auto& b : stages_[i].blocks) {        // relu(x + conv(relu(conv(x))))
                Tensor mid(c, cur.h, cur.w, 1, tp), nxt(c, cur.h, cur.w, 1, tp);
                nn::conv2d(b[0], cur, mid, true, nullptr, tp);
                nn::conv2d(b[1], mid, nxt, true, &cur, tp);
                cur = std::move(nxt);
            }
            cs[i] = std::move(cur);
        }
        Tensor cat1(NECK * 4, H4, W4, 1, tp);                    // merge 的输入：1/4 … 1/32 四级特征都放大到 1/4
        Tensor ps[5];
        for (int i = 0; i < 5; ++i) {
            ps[i] = Tensor(NECK, cs[i].h, cs[i].w, 1, tp);
            nn::conv2d(lat_[i], cs[i], ps[i], false, nullptr, tp);
            cs[i] = Tensor();
        }
        for (int i = 3; i >= 0; --i) {                       // 自顶向下
            nn::add_nearest_up(ps[i], ps[i + 1], tp);
            Tensor o = i == 0 ? cat1.slice(0, NECK) : Tensor(NECK, ps[i].h, ps[i].w, 1, tp);
            nn::conv2d(td_[i], ps[i], o, true, nullptr, tp);
            ps[i] = std::move(o);
        }
        ps[4] = Tensor();
        for (int i = 1; i <= 3; ++i) {                       // 自底向上
            Tensor dn(NECK, ps[i].h, ps[i].w, 1, tp), o(NECK, ps[i].h, ps[i].w, 1, tp);
            nn::conv2d(bu_down_[i - 1], ps[i - 1], dn, true, nullptr, tp);
            nn::add_inplace(dn, ps[i], tp);
            nn::conv2d(bu_[i - 1], dn, o, true, nullptr, tp);
            ps[i] = std::move(o);
        }
        for (int i = 1; i <= 3; ++i) {
            Tensor dst = cat1.slice(NECK * i, NECK);
            nn::upsample_bilinear(ps[i], dst, tp);
            ps[i] = Tensor();
        }
        {
            Tensor m(NECK, H4, W4, 0, tp), u(HEAD, H4, W4, 0, tp);
            nn::conv2d(merge_, cat1, m, true, nullptr, tp);
            cat1 = Tensor();
            nn::conv2d(up_, m, u, false, nullptr, tp);
            Tensor dst = cat2.slice(0, HEAD);
            nn::upsample_bilinear(u, dst, tp);
        }
        Tensor f0(HEAD, H2, W2, 1, tp), f1(HEAD, H2, W2, 0, tp), out(N_OUT, H2, W2, 0, tp);
        nn::conv2d(fuse_[0], cat2, f0, true, nullptr, tp);
        nn::conv2d(fuse_[1], f0, f1, true, nullptr, tp);
        nn::conv2d(out_, f1, out, false, nullptr, tp);
        return out;
    }
};

// ============================================================ 识别 ============================================================
class RecModel {
    static constexpr int D1 = 96, D2 = 192, D3 = 320, LAYERS = 3, HEADS = 5, MLP = 3;
    static constexpr int DEPTHS[3] = {3, 6, 3};

    struct Block { Conv c1, c2, c3; };
    struct Down { nn::DwConv dw; Conv pw; };
    struct Layer {
        std::vector<float> pos_w, pos_b, n1g, n1b, n2g, n2b;
        Conv qkv, proj, mlp1, mlp2;
    };
    Conv stem_[2], squash_, head_;
    std::vector<Block> stage_[3];
    Down down_[2];
    Layer layers_[LAYERS];
    std::vector<float> norm_g_, norm_b_;
    int classes_ = 0;

    static void take_block(Taker& t, Block& b, int c) {
        t.conv(b.c1, c / 2, c, 1, 1);
        t.conv(b.c2, c / 2, c / 2, 3, 1);
        t.conv(b.c3, c, c / 2, 1, 1);
    }
    static void take_down(Taker& t, Down& d, int cin, int cout) {
        const onnx::Weights::ConvW& c = t.raw_conv({cin, 1, 3, 3});
        d.dw.init(cin, 2, c.w->data.data(), c.b->data.data());
        t.conv(d.pw, cout, cin, 1, 1);
    }
    // x + c3(gelu(c2(gelu(c1(x)))))
    static Tensor run_block(const Block& b, const Tensor& x) {
        Tensor y1(b.c1.oc, x.h, x.w, 1), y2(b.c2.oc, x.h, x.w, 0), o(x.c, x.h, x.w, 1);
        nn::conv2d(b.c1, x, y1);
        nn::gelu_inplace(y1);
        nn::conv2d(b.c2, y1, y2);
        nn::gelu_inplace(y2);
        nn::conv2d(b.c3, y2, o, false, &x);
        return o;
    }
    static Tensor run_down(const Down& d, const Tensor& x) {
        Tensor t(x.c, x.h / 2, x.w, 0), o(d.pw.oc, x.h / 2, x.w, 1);
        nn::dwconv3x3(d.dw, x, t);
        nn::conv2d(d.pw, t, o);
        return o;
    }

public:
    static constexpr int H = 48;             // 输入高度

    RecModel(const std::string& path, int num_chars) {
        const onnx::Weights w = onnx::load(path);
        if (w.linears.empty()) throw std::runtime_error("rec.onnx: 没有找到分类层");
        classes_ = static_cast<int>(w.linears.back().w->dims.at(1));
        if (classes_ != num_chars + 1) throw std::runtime_error("rec.onnx 的类别数与 charset.txt 的字符数对不上");
        Taker t(w, "rec.onnx");
        t.conv(stem_[0], D1 / 2, 3, 3, 2);
        t.conv(stem_[1], D1, D1 / 2, 3, 2);
        const int dims[3] = {D1, D2, D3};
        for (int s = 0; s < 3; ++s) {
            if (s > 0) take_down(t, down_[s - 1], dims[s - 1], dims[s]);
            stage_[s] = std::vector<Block>(DEPTHS[s]);
            for (Block& b : stage_[s]) take_block(t, b, dims[s]);
        }
        t.conv(squash_, D3, D3, 3, 1, 1, 1, 0, 0);
        for (Layer& l : layers_) {
            const onnx::Weights::ConvW& c = t.raw_conv({D3, 1, 7});
            l.pos_w = c.w->data;
            l.pos_b = c.b->data;
            t.norm(l.n1g, l.n1b, D3);
            t.linear(l.qkv, D3, D3 * 3);
            t.linear(l.proj, D3, D3);
            t.norm(l.n2g, l.n2b, D3);
            t.linear(l.mlp1, D3, D3 * MLP);
            t.linear(l.mlp2, D3 * MLP, D3);
        }
        t.norm(norm_g_, norm_b_, D3);
        t.linear(head_, D3, classes_);
        t.finish();
    }
    int classes() const { return classes_; }

    // x: [3, 48, W]（带 1 圈零边，W 是 32 的倍数）→ [类别数, 1, W/4] 的 logits（通道 = 类别，列 = 时间步）
    Tensor forward(const Tensor& x) const {
        if (x.h != H || x.w % 32) throw std::logic_error("RecModel: 输入必须是 48 高、宽为 32 的倍数");
        Tensor cur;
        {
            Tensor a(D1 / 2, H / 2, x.w / 2, 1);
            nn::conv2d(stem_[0], x, a);
            nn::gelu_inplace(a);
            cur = Tensor(D1, H / 4, x.w / 4, 1);
            nn::conv2d(stem_[1], a, cur);
            nn::gelu_inplace(cur);
        }
        for (int s = 0; s < 3; ++s) {
            if (s > 0) cur = run_down(down_[s - 1], cur);
            for (const Block& b : stage_[s]) cur = run_block(b, cur);
        }
        const int T = cur.w;
        Tensor seq(D3, 1, T, 0);
        nn::conv2d(squash_, cur, seq);
        cur = Tensor();
        Tensor nrm(D3, 1, T, 0);
        for (const Layer& l : layers_) {
            nn::add_dwconv1d_k7(seq, l.pos_w.data(), l.pos_b.data());
            {
                Tensor qkv(D3 * 3, 1, T, 0), att(D3, 1, T, 0), o(D3, 1, T, 0);
                nn::layer_norm(seq, nrm, l.n1g.data(), l.n1b.data());
                nn::conv2d(l.qkv, nrm, qkv);
                nn::attention(qkv, att, HEADS);
                nn::conv2d(l.proj, att, o, false, &seq);       // seq + proj(attn)
                seq = std::move(o);
            }
            {
                Tensor hid(D3 * MLP, 1, T, 0), o(D3, 1, T, 0);
                nn::layer_norm(seq, nrm, l.n2g.data(), l.n2b.data());
                nn::conv2d(l.mlp1, nrm, hid);
                nn::gelu_inplace(hid);
                nn::conv2d(l.mlp2, hid, o, false, &seq);       // seq + mlp
                seq = std::move(o);
            }
        }
        nn::layer_norm(seq, nrm, norm_g_.data(), norm_b_.data());
        Tensor logits(classes_, 1, T, 0);
        nn::conv2d(head_, nrm, logits);
        return logits;
    }
};

}  // namespace models

#endif
