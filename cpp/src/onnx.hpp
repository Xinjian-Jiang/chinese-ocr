// 从 .onnx 文件里把权重读出来。只解析用得到的那一点 protobuf：
// 按计算图里节点出现的顺序，收集每个 Conv、带权重的 MatMul（+ 紧跟的 Add 偏置）、LayerNormalization 的参数。
// 网络结构本身不从文件里读，在 models.hpp 里写死；这里读到的形状会在那边逐个核对。
#ifndef OCR_ONNX_HPP
#define OCR_ONNX_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "png.hpp"

namespace onnx {

struct Blob {                        // 一个 float32 初始值
    std::vector<std::int64_t> dims;
    std::vector<float> data;
};

struct Weights {
    struct ConvW { const Blob* w; const Blob* b; };
    struct LinearW { const Blob* w; const Blob* b; };
    struct NormW { const Blob* g; const Blob* b; };
    std::vector<ConvW> convs;
    std::vector<LinearW> linears;
    std::vector<NormW> norms;
    std::unordered_map<std::string, Blob> blobs;
};

namespace detail {

struct Reader {
    const std::uint8_t* p;
    const std::uint8_t* end;
    bool more() const { return p < end; }
    std::uint64_t varint() {
        std::uint64_t v = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            if (p >= end) throw std::runtime_error("ONNX: 文件不完整");
            std::uint8_t b = *p++;
            v |= static_cast<std::uint64_t>(b & 0x7F) << shift;
            if (!(b & 0x80)) return v;
        }
        throw std::runtime_error("ONNX: varint 过长");
    }
    // 读一个字段头；长度前缀型字段把内容范围放进 sub
    int field(int& wire, Reader& sub, std::uint64_t& val) {
        std::uint64_t key = varint();
        wire = static_cast<int>(key & 7);
        switch (wire) {
            case 0: val = varint(); break;
            case 1: skip(8); break;
            case 5: skip(4); break;
            case 2: {
                std::uint64_t n = varint();
                if (n > static_cast<std::uint64_t>(end - p)) throw std::runtime_error("ONNX: 文件不完整");
                sub = Reader{p, p + n};
                p += n;
                break;
            }
            default: throw std::runtime_error("ONNX: 不支持的 protobuf 编码");
        }
        return static_cast<int>(key >> 3);
    }
    void skip(std::size_t n) {
        if (n > static_cast<std::size_t>(end - p)) throw std::runtime_error("ONNX: 文件不完整");
        p += n;
    }
    std::string str() const { return std::string(reinterpret_cast<const char*>(p), static_cast<std::size_t>(end - p)); }
};

}  // namespace detail

inline Weights load(const std::string& path) {
    using detail::Reader;
    const std::vector<std::uint8_t> file = img::read_file(path);
    Reader model{file.data(), file.data() + file.size()};
    Reader graph{nullptr, nullptr};
    int wire;
    std::uint64_t val;
    while (model.more()) {
        Reader sub{nullptr, nullptr};
        if (model.field(wire, sub, val) == 7 && wire == 2) graph = sub;     // ModelProto.graph
    }
    if (!graph.p) throw std::runtime_error("ONNX: 找不到计算图: " + path);

    struct Node { std::string op; std::vector<std::string> in, out; };
    std::vector<Node> nodes;
    Weights W;
    while (graph.more()) {
        Reader sub{nullptr, nullptr};
        int f = graph.field(wire, sub, val);
        if (f == 1 && wire == 2) {                    // GraphProto.node
            Node n;
            while (sub.more()) {
                Reader s2{nullptr, nullptr};
                int g = sub.field(wire, s2, val);
                if (wire != 2) continue;
                if (g == 1) n.in.push_back(s2.str());
                else if (g == 2) n.out.push_back(s2.str());
                else if (g == 4) n.op = s2.str();
            }
            nodes.push_back(std::move(n));
        } else if (f == 5 && wire == 2) {             // GraphProto.initializer (TensorProto)
            Blob b;
            std::string name;
            int dtype = 0;
            Reader raw{nullptr, nullptr};
            while (sub.more()) {
                Reader s2{nullptr, nullptr};
                int g = sub.field(wire, s2, val);
                if (g == 1 && wire == 0) b.dims.push_back(static_cast<std::int64_t>(val));
                else if (g == 1 && wire == 2) while (s2.more()) b.dims.push_back(static_cast<std::int64_t>(s2.varint()));
                else if (g == 2 && wire == 0) dtype = static_cast<int>(val);
                else if (g == 8 && wire == 2) name = s2.str();
                else if (g == 9 && wire == 2) raw = s2;
            }
            if (dtype != 1 || !raw.p) continue;       // 只要 float32、raw_data 形式的（导出脚本产生的权重都是这样）
            std::size_t n = static_cast<std::size_t>(raw.end - raw.p) / 4;
            b.data.resize(n);
            std::memcpy(b.data.data(), raw.p, n * 4);
            W.blobs.emplace(std::move(name), std::move(b));
        }
    }

    auto blob = [&](const std::string& name) -> const Blob* {
        auto it = W.blobs.find(name);
        return it == W.blobs.end() ? nullptr : &it->second;
    };
    std::unordered_map<std::string, std::size_t> pending;     // MatMul 的输出名 → linears 下标，等后面的 Add 补上偏置
    for (const Node& n : nodes) {
        if (n.op == "Conv" && n.in.size() >= 2) {
            const Blob* w = blob(n.in[1]);
            if (!w) throw std::runtime_error("ONNX: 卷积权重不是常量");
            W.convs.push_back({w, n.in.size() > 2 ? blob(n.in[2]) : nullptr});
        } else if (n.op == "MatMul" && n.in.size() == 2) {
            if (const Blob* w = blob(n.in[1])) {
                pending[n.out.at(0)] = W.linears.size();
                W.linears.push_back({w, nullptr});
            }
        } else if (n.op == "Add" && n.in.size() == 2) {
            for (int k = 0; k < 2; ++k) {
                auto it = pending.find(n.in[k]);
                const Blob* b = blob(n.in[1 - k]);
                if (it != pending.end() && b) W.linears[it->second].b = b;
            }
        } else if (n.op == "LayerNormalization" && n.in.size() == 3) {
            W.norms.push_back({blob(n.in[1]), blob(n.in[2])});
        }
    }
    return W;
}

}  // namespace onnx

#endif
