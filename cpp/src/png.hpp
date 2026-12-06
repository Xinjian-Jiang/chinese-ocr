// PNG 解码（自带 inflate），只用标准库。输出 8 位 RGB；带透明度的图按 PIL 的 alpha_composite 规则铺到白底上，
// 与 ocr_lite.to_rgb() 的行为一致。不支持隔行扫描（Adam7）的 PNG。
#ifndef OCR_PNG_HPP
#define OCR_PNG_HPP

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace img {

struct Image {            // 8 位 RGB，按行连续存放（HWC）
    int w = 0, h = 0;
    std::vector<std::uint8_t> d;
    const std::uint8_t* row(int y) const { return d.data() + static_cast<std::size_t>(y) * w * 3; }
    std::uint8_t* row(int y) { return d.data() + static_cast<std::size_t>(y) * w * 3; }
};

namespace detail {

// ---------------- inflate (RFC 1951) ----------------
class Inflater {
    static constexpr int FAST_BITS = 11;
    struct Huff {
        std::uint16_t fast[1 << FAST_BITS];   // (符号 << 4) | 码长；0 表示码长超过 FAST_BITS，走慢路径
        std::uint16_t count[16];
        std::uint16_t symbol[320];
    };

    const std::uint8_t* in_;
    std::size_t n_, pos_ = 0;
    std::uint64_t bits_ = 0;
    int cnt_ = 0;

    void refill() {
        while (cnt_ <= 56 && pos_ < n_) {
            bits_ |= static_cast<std::uint64_t>(in_[pos_++]) << cnt_;
            cnt_ += 8;
        }
    }
    std::uint32_t get(int k) {
        if (k == 0) return 0;
        if (cnt_ < k) {
            refill();
            if (cnt_ < k) throw std::runtime_error("PNG: 压缩数据不完整");
        }
        std::uint32_t v = static_cast<std::uint32_t>(bits_ & ((std::uint64_t(1) << k) - 1));
        bits_ >>= k;
        cnt_ -= k;
        return v;
    }

    static void build(Huff& h, const std::uint8_t* len, int n) {
        std::memset(h.fast, 0, sizeof(h.fast));
        std::memset(h.count, 0, sizeof(h.count));
        for (int i = 0; i < n; ++i) ++h.count[len[i]];
        h.count[0] = 0;
        std::uint16_t offs[16];
        offs[1] = 0;
        for (int l = 1; l < 15; ++l) offs[l + 1] = static_cast<std::uint16_t>(offs[l] + h.count[l]);
        std::uint16_t next[16];
        std::memcpy(next, offs, sizeof(next));
        for (int i = 0; i < n; ++i)
            if (len[i]) h.symbol[next[len[i]]++] = static_cast<std::uint16_t>(i);
        // 规范码：同一码长内按符号递增
        int code = 0;
        int idx = 0;
        for (int l = 1; l <= 15; ++l) {
            for (int k = 0; k < h.count[l]; ++k, ++idx, ++code) {
                if (l > FAST_BITS) continue;
                int rev = 0;
                for (int b = 0; b < l; ++b) rev |= ((code >> b) & 1) << (l - 1 - b);
                std::uint16_t e = static_cast<std::uint16_t>((h.symbol[idx] << 4) | l);
                for (int j = rev; j < (1 << FAST_BITS); j += (1 << l)) h.fast[j] = e;
            }
            code <<= 1;
        }
    }

    int decode(const Huff& h) {
        if (cnt_ < 15) refill();
        std::uint16_t e = h.fast[bits_ & ((1u << FAST_BITS) - 1)];
        if (e) {
            int l = e & 15;
            if (l > cnt_) throw std::runtime_error("PNG: 压缩数据不完整");
            bits_ >>= l;
            cnt_ -= l;
            return e >> 4;
        }
        int code = 0, first = 0, index = 0;
        for (int l = 1; l <= 15; ++l) {
            if (cnt_ < 1) throw std::runtime_error("PNG: 压缩数据不完整");
            code |= static_cast<int>(bits_ & 1);
            bits_ >>= 1;
            --cnt_;
            int c = h.count[l];
            if (code - c < first) return h.symbol[index + (code - first)];
            index += c;
            first += c;
            first <<= 1;
            code <<= 1;
        }
        throw std::runtime_error("PNG: 无效的哈夫曼码");
    }

    void codes(std::vector<std::uint8_t>& out, const Huff& lit, const Huff& dist) {
        static constexpr std::uint16_t LBASE[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
        static constexpr std::uint8_t LEXT[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
        static constexpr std::uint16_t DBASE[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
        static constexpr std::uint8_t DEXT[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
        for (;;) {
            int s = decode(lit);
            if (s < 256) {
                out.push_back(static_cast<std::uint8_t>(s));
            } else if (s == 256) {
                return;
            } else {
                s -= 257;
                if (s >= 29) throw std::runtime_error("PNG: 无效的长度码");
                std::size_t len = LBASE[s] + get(LEXT[s]);
                int ds = decode(dist);
                if (ds >= 30) throw std::runtime_error("PNG: 无效的距离码");
                std::size_t d = DBASE[ds] + get(DEXT[ds]);
                std::size_t n = out.size();
                if (d > n) throw std::runtime_error("PNG: 距离超出已解码数据");
                out.resize(n + len);
                std::uint8_t* p = out.data() + n;
                const std::uint8_t* q = p - d;
                if (d >= len) std::memcpy(p, q, len);
                else for (std::size_t i = 0; i < len; ++i) p[i] = q[i];
            }
        }
    }

public:
    Inflater(const std::uint8_t* in, std::size_t n) : in_(in), n_(n) {}

    void run(std::vector<std::uint8_t>& out) {
        static constexpr std::uint8_t ORDER[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
        std::vector<Huff> tabs(3);
        Huff &lit = tabs[0], &dist = tabs[1], &cl = tabs[2];
        for (;;) {
            std::uint32_t last = get(1), type = get(2);
            if (type == 0) {
                int drop = cnt_ & 7;
                bits_ >>= drop;
                cnt_ -= drop;
                std::uint32_t len = get(16), nlen = get(16);
                if ((len ^ 0xFFFFu) != nlen) throw std::runtime_error("PNG: 存储块长度校验失败");
                for (std::uint32_t i = 0; i < len; ++i) out.push_back(static_cast<std::uint8_t>(get(8)));
            } else if (type == 1 || type == 2) {
                std::uint8_t lens[320];
                if (type == 1) {
                    for (int i = 0; i < 288; ++i) lens[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
                    build(lit, lens, 288);
                    for (int i = 0; i < 30; ++i) lens[i] = 5;
                    build(dist, lens, 30);
                } else {
                    int nl = static_cast<int>(get(5)) + 257, nd = static_cast<int>(get(5)) + 1, nc = static_cast<int>(get(4)) + 4;
                    std::uint8_t cls[19] = {};
                    for (int i = 0; i < nc; ++i) cls[ORDER[i]] = static_cast<std::uint8_t>(get(3));
                    build(cl, cls, 19);
                    int i = 0;
                    while (i < nl + nd) {
                        int s = decode(cl);
                        if (s < 16) {
                            lens[i++] = static_cast<std::uint8_t>(s);
                        } else {
                            int rep;
                            std::uint8_t v = 0;
                            if (s == 16) {
                                if (i == 0) throw std::runtime_error("PNG: 无效的码长重复");
                                v = lens[i - 1];
                                rep = 3 + static_cast<int>(get(2));
                            } else if (s == 17) {
                                rep = 3 + static_cast<int>(get(3));
                            } else {
                                rep = 11 + static_cast<int>(get(7));
                            }
                            if (i + rep > nl + nd) throw std::runtime_error("PNG: 码长表越界");
                            while (rep--) lens[i++] = v;
                        }
                    }
                    build(lit, lens, nl);
                    build(dist, lens + nl, nd);
                }
                codes(out, lit, dist);
            } else {
                throw std::runtime_error("PNG: 无效的压缩块类型");
            }
            if (last) break;
        }
    }
};

inline std::uint32_t be32(const std::uint8_t* p) {
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | p[3];
}

// PIL 的 Image.alpha_composite(白底, 图) 再丢掉 alpha：整数运算，逐位一致
inline std::uint8_t over_white(std::uint32_t v, std::uint32_t a) {
    if (a == 0) return 255;
    std::uint32_t coef1 = a * 128u, coef2 = 255u * 128u - coef1;
    std::uint32_t t = v * coef1 + 255u * coef2 + (0x80u << 7);
    return static_cast<std::uint8_t>((((t >> 8) + t) >> 8) >> 7);
}

}  // namespace detail

inline std::vector<std::uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("打不开文件: " + path);
    f.seekg(0, std::ios::end);
    std::streamoff n = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(n));
    if (n > 0) f.read(reinterpret_cast<char*>(buf.data()), n);
    if (!f) throw std::runtime_error("读取失败: " + path);
    return buf;
}

inline Image decode_png(const std::vector<std::uint8_t>& file) {
    using namespace detail;
    static constexpr std::uint8_t SIG[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (file.size() < 8 || std::memcmp(file.data(), SIG, 8) != 0) throw std::runtime_error("不是 PNG 文件（这个程序只支持 PNG 和 PPM）");
    int W = 0, H = 0, depth = 0, ctype = 0, interlace = 0;
    std::vector<std::uint8_t> idat, plte, trns;
    bool has_trns = false;
    std::size_t pos = 8;
    while (pos + 12 <= file.size()) {
        std::size_t len = be32(&file[pos]);
        const std::uint8_t* type = &file[pos + 4];
        const std::uint8_t* data = &file[pos + 8];
        if (pos + 12 + len > file.size()) throw std::runtime_error("PNG: 数据块不完整");
        if (std::memcmp(type, "IHDR", 4) == 0) {
            if (len < 13) throw std::runtime_error("PNG: IHDR 太短");
            W = static_cast<int>(be32(data));
            H = static_cast<int>(be32(data + 4));
            depth = data[8];
            ctype = data[9];
            interlace = data[12];
        } else if (std::memcmp(type, "PLTE", 4) == 0) {
            plte.assign(data, data + len);
        } else if (std::memcmp(type, "tRNS", 4) == 0) {
            trns.assign(data, data + len);
            has_trns = true;
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            idat.insert(idat.end(), data, data + len);
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            break;
        }
        pos += 12 + len;
    }
    if (W <= 0 || H <= 0) throw std::runtime_error("PNG: 缺少 IHDR");
    if (interlace) throw std::runtime_error("PNG: 不支持隔行扫描（Adam7）的图");
    int channels;
    switch (ctype) {
        case 0: channels = 1; break;
        case 2: channels = 3; break;
        case 3: channels = 1; break;
        case 4: channels = 2; break;
        case 6: channels = 4; break;
        default: throw std::runtime_error("PNG: 无效的颜色类型");
    }
    if (!(depth == 8 || depth == 16 || ((ctype == 0 || ctype == 3) && (depth == 1 || depth == 2 || depth == 4))) || (ctype == 3 && depth == 16))
        throw std::runtime_error("PNG: 不支持的位深");
    const int bits_pp = channels * depth;
    const std::size_t stride = (static_cast<std::size_t>(W) * bits_pp + 7) / 8;
    const std::size_t bpp = bits_pp >= 8 ? bits_pp / 8 : 1;

    if (idat.size() < 2 || (idat[0] & 15) != 8) throw std::runtime_error("PNG: 无效的 zlib 头");
    std::vector<std::uint8_t> raw;
    raw.reserve((stride + 1) * H + 64);
    Inflater(idat.data() + 2, idat.size() - 2).run(raw);
    if (raw.size() < (stride + 1) * H) throw std::runtime_error("PNG: 像素数据不完整");

    // 还原行滤波
    std::vector<std::uint8_t> zero(stride, 0);
    for (int y = 0; y < H; ++y) {
        std::uint8_t* cur = raw.data() + static_cast<std::size_t>(y) * (stride + 1);
        const std::uint8_t* up = y ? cur - (stride + 1) + 1 : zero.data();
        int ft = cur[0];
        ++cur;
        switch (ft) {
            case 0: break;
            case 1:
                for (std::size_t i = bpp; i < stride; ++i) cur[i] = static_cast<std::uint8_t>(cur[i] + cur[i - bpp]);
                break;
            case 2:
                for (std::size_t i = 0; i < stride; ++i) cur[i] = static_cast<std::uint8_t>(cur[i] + up[i]);
                break;
            case 3:
                for (std::size_t i = 0; i < bpp && i < stride; ++i) cur[i] = static_cast<std::uint8_t>(cur[i] + (up[i] >> 1));
                for (std::size_t i = bpp; i < stride; ++i) cur[i] = static_cast<std::uint8_t>(cur[i] + ((cur[i - bpp] + up[i]) >> 1));
                break;
            case 4:
                for (std::size_t i = 0; i < bpp && i < stride; ++i) cur[i] = static_cast<std::uint8_t>(cur[i] + up[i]);
                for (std::size_t i = bpp; i < stride; ++i) {
                    int a = cur[i - bpp], b = up[i], c = up[i - bpp];
                    int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
                    int pred = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
                    cur[i] = static_cast<std::uint8_t>(cur[i] + pred);
                }
                break;
            default: throw std::runtime_error("PNG: 无效的行滤波类型");
        }
    }

    Image im;
    im.w = W;
    im.h = H;
    im.d.resize(static_cast<std::size_t>(W) * H * 3);
    const int step = depth == 16 ? 2 : 1;      // 16 位只取高字节
    for (int y = 0; y < H; ++y) {
        const std::uint8_t* s = raw.data() + static_cast<std::size_t>(y) * (stride + 1) + 1;
        std::uint8_t* o = im.row(y);
        if (ctype == 2) {
            for (int x = 0; x < W; ++x, o += 3, s += 3 * step) { o[0] = s[0]; o[1] = s[step]; o[2] = s[2 * step]; }
        } else if (ctype == 6) {
            for (int x = 0; x < W; ++x, o += 3, s += 4 * step) {
                std::uint32_t a = s[3 * step];
                o[0] = over_white(s[0], a); o[1] = over_white(s[step], a); o[2] = over_white(s[2 * step], a);
            }
        } else if (ctype == 4) {
            for (int x = 0; x < W; ++x, o += 3, s += 2 * step) o[0] = o[1] = o[2] = over_white(s[0], s[step]);
        } else {
            for (int x = 0; x < W; ++x, o += 3) {
                std::uint32_t v;
                if (depth >= 8) v = s[static_cast<std::size_t>(x) * step];
                else v = (s[(static_cast<std::size_t>(x) * depth) >> 3] >> (8 - depth - ((x * depth) & 7))) & ((1u << depth) - 1);
                if (ctype == 0) {
                    if (depth < 8) v = v * 255u / ((1u << depth) - 1);
                    o[0] = o[1] = o[2] = static_cast<std::uint8_t>(v);
                } else {
                    if (v * 3 + 2 >= plte.size()) { o[0] = o[1] = o[2] = 0; continue; }
                    std::uint32_t a = has_trns && v < trns.size() ? trns[v] : 255u;
                    o[0] = over_white(plte[v * 3], a); o[1] = over_white(plte[v * 3 + 1], a); o[2] = over_white(plte[v * 3 + 2], a);
                }
            }
        }
    }
    return im;
}

// 二进制 PPM (P6, 最大值 255)，方便不经过 PNG 喂图
inline Image decode_ppm(const std::vector<std::uint8_t>& file) {
    std::size_t pos = 2;
    auto next_int = [&]() {
        for (;;) {
            while (pos < file.size() && (file[pos] == ' ' || file[pos] == '\n' || file[pos] == '\r' || file[pos] == '\t')) ++pos;
            if (pos < file.size() && file[pos] == '#') { while (pos < file.size() && file[pos] != '\n') ++pos; continue; }
            break;
        }
        long v = 0;
        bool any = false;
        while (pos < file.size() && file[pos] >= '0' && file[pos] <= '9') { v = v * 10 + (file[pos++] - '0'); any = true; }
        if (!any) throw std::runtime_error("PPM: 文件头无效");
        return v;
    };
    Image im;
    im.w = static_cast<int>(next_int());
    im.h = static_cast<int>(next_int());
    if (next_int() != 255) throw std::runtime_error("PPM: 只支持最大值 255");
    ++pos;
    std::size_t n = static_cast<std::size_t>(im.w) * im.h * 3;
    if (im.w <= 0 || im.h <= 0 || pos + n > file.size()) throw std::runtime_error("PPM: 像素数据不完整");
    im.d.assign(file.begin() + static_cast<std::ptrdiff_t>(pos), file.begin() + static_cast<std::ptrdiff_t>(pos + n));
    return im;
}

inline Image load_image(const std::string& path) {
    std::vector<std::uint8_t> file = read_file(path);
    if (file.size() >= 2 && file[0] == 'P' && file[1] == '6') return decode_ppm(file);
    return decode_png(file);
}

}  // namespace img

#endif
