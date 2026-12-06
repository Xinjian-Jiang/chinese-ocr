# 只需要一个支持 C++20 的编译器（在 g++ 13.3 和 clang++ 18 上测过），没有任何第三方依赖。
#   make            编译出 ./ocr
#   make CXX=clang++
#   make clean
CXX      ?= g++
# -march=native + 512 位向量：全部加速都来自编译器的自动向量化，源码里没有内建函数。
# -ffp-contract=off：不让编译器擅自把 a*b+c 合并成 FMA（图像缩放要与 OpenCV 逐位一致）；需要 FMA 的地方源码里明确写了 std::fma。
CXXFLAGS ?= -O3 -march=native -mprefer-vector-width=512 -ffp-contract=off
WARN     := -Wall -Wextra -pedantic-errors
HEADERS  := $(wildcard src/*.hpp)

ocr: src/main.cpp src/kernel.cpp $(HEADERS)
	$(CXX) -std=c++20 $(CXXFLAGS) $(WARN) -pthread src/main.cpp src/kernel.cpp -o $@

clean:
	rm -f ocr

.PHONY: clean
