// 中英文 OCR 的 C++20 推理程序：只用标准库，功能与 src/ocr_lite.py 相同。
//
//   ocr 图片 [--json] [--scale 2] [--threads 32] [--models 目录]
//   ocr 图片1 图片2 … --jsonl          每张图输出一行 JSON（{"file": …, "items": […]}）
//   ocr --list 列表文件 --jsonl        列表文件里一行一个图片路径
//   ocr 图片 --time [--repeat 5]       把各阶段耗时打印到标准错误；--repeat 重复跑同一张图
//   ocr 图片 --roi x0,y0,x1,y1         只识别这块区域（原图像素坐标），输出的框仍是原图坐标
//   ocr --serve                        常驻：模型只加载一次，标准输入连续送二进制 PPM（P6），每张图回一行 JSON（条目数组），输入关闭就退出
//
// 需要模型目录（默认是可执行文件旁边的 ../models）下的 det.onnx、rec.onnx、charset.txt。
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "pipeline.hpp"

namespace {

double seconds() { return ocr::detail::now(); }

[[noreturn]] void usage(const char* prog) {
    std::cerr << "用法: " << prog << " 图片... [--json | --jsonl] [--scale 倍数] [--threads 线程数] [--models 目录] [--list 列表文件] [--time] [--repeat 次数] [--roi x0,y0,x1,y1]\n      " << prog << " --serve [--scale 倍数] [--threads 线程数] [--models 目录] [--roi x0,y0,x1,y1]\n";
    std::exit(2);
}

// "x0,y0,x1,y1" → 四个数；格式不对或 x1<=x0、y1<=y0 时返回 false
bool parse_roi(const std::string& s, double (&roi)[4]) {
    std::size_t pos = 0;
    for (int k = 0; k < 4; ++k) {
        const std::size_t end = k < 3 ? s.find(',', pos) : s.size();
        if (end == std::string::npos || end == pos) return false;
        const std::string t = s.substr(pos, end - pos);
        char* stop = nullptr;
        roi[k] = std::strtod(t.c_str(), &stop);
        if (stop != t.c_str() + t.size()) return false;
        pos = end + 1;
    }
    return roi[2] > roi[0] && roi[3] > roi[1];
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> files;
    std::string model_dir, list_file;
    bool json = false, jsonl = false, show_time = false, serve = false;
    double scale = 1.0;
    int threads = 32, repeat = 1;
    double roi[4] = {0, 0, 0, 0};
    bool use_roi = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) usage(argv[0]);
            return argv[++i];
        };
        if (a == "--json") json = true;
        else if (a == "--jsonl") jsonl = true;
        else if (a == "--time") show_time = true;
        else if (a == "--serve") serve = true;
        else if (a == "--scale") scale = std::atof(value().c_str());
        else if (a == "--threads") threads = std::atoi(value().c_str());
        else if (a == "--repeat") repeat = std::max(1, std::atoi(value().c_str()));
        else if (a == "--models") model_dir = value();
        else if (a == "--list") list_file = value();
        else if (a == "--roi") {
            if (!parse_roi(value(), roi)) { std::cerr << "--roi 应为 x0,y0,x1,y1，且 x1>x0、y1>y0\n"; std::exit(2); }
            use_roi = true;
        }
        else if (a.rfind("--", 0) == 0) usage(argv[0]);
        else files.push_back(a);
    }
    try {
        if (!list_file.empty()) {
            std::ifstream f(list_file);
            if (!f) throw std::runtime_error("打不开列表文件: " + list_file);
            for (std::string line; std::getline(f, line);)
                if (!line.empty()) files.push_back(line);
        }
        if ((files.empty() && !serve) || scale <= 0 || threads < 1) usage(argv[0]);
        if (model_dir.empty()) {
            std::error_code ec;
            std::filesystem::path exe = std::filesystem::weakly_canonical(std::filesystem::path(argv[0]), ec);
            model_dir = (exe.parent_path().parent_path() / "models").string();
        }

        const double t_load0 = seconds();
        ocr::OCR engine(model_dir, threads);
        const double t_load = seconds() - t_load0;
        if (show_time) std::fprintf(stderr, "加载模型 %.3f 秒（%d 线程）\n", t_load, threads);

        if (serve) {
            // 常驻：一张图 = 一个二进制 PPM（"P6 宽 高 255" + 一个空白字符 + 宽×高×3 字节 RGB），识别完回一行 JSON 并立刻刷出去。
            for (std::string magic; std::cin >> magic;) {
                img::Image im;
                int maxv = 0;
                if (magic != "P6" || !(std::cin >> im.w >> im.h >> maxv) || maxv != 255 || im.w <= 0 || im.h <= 0)
                    throw std::runtime_error("--serve: 标准输入要的是二进制 PPM（P6，最大值 255）");
                std::cin.get();
                im.d.resize(static_cast<std::size_t>(im.w) * im.h * 3);
                if (!std::cin.read(reinterpret_cast<char*>(im.d.data()), static_cast<std::streamsize>(im.d.size())))
                    throw std::runtime_error("--serve: 像素数据不完整");
                std::cout << ocr::to_json(use_roi ? engine.read(im, roi, scale) : engine.read(im, scale), false) << "\n";
                std::cout.flush();
            }
            return 0;
        }

        for (const std::string& file : files) {
            const double t0 = seconds();
            const img::Image im = img::load_image(file);
            const double t_decode = seconds() - t0;
            std::vector<ocr::Item> items;
            std::vector<double> totals;
            ocr::Timing best{};
            for (int r = 0; r < repeat; ++r) {
                engine.timing = ocr::Timing{};
                const double t1 = seconds();
                items = use_roi ? engine.read(im, roi, scale) : engine.read(im, scale);
                const double dt = seconds() - t1;
                if (totals.empty() || dt < *std::min_element(totals.begin(), totals.end())) best = engine.timing;
                totals.push_back(dt);
            }
            if (show_time) {
                std::vector<double> sorted = totals;
                std::sort(sorted.begin(), sorted.end());
                std::fprintf(stderr, "%s  %dx%d  %d 个框\n  读图 %.3f 秒；推理 首次 %.3f 秒", file.c_str(), im.w, im.h, best.boxes, t_decode, totals[0]);
                if (repeat > 1) std::fprintf(stderr, "，%d 次里最快 %.3f 秒、中位 %.3f 秒", repeat, sorted[0], sorted[sorted.size() / 2]);
                std::fprintf(stderr, "\n  最快那次的分解：检测网络 %.3f + 框解码 %.3f + 裁剪 %.3f + 识别 %.3f\n", best.det, best.decode, best.crop, best.rec);
            }
            if (jsonl) std::cout << "{\"file\": " << ocr::json_str(file) << ", \"items\": " << ocr::to_json(items, false) << "}\n";
            else if (json) std::cout << ocr::to_json(items, true) << "\n";
            else std::cout << ocr::OCR::to_text(items) << "\n";
            std::cout.flush();
        }
    } catch (const std::exception& e) {
        std::cerr << "错误: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
