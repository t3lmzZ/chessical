// the engine as a library: its body (without main and without the built-in network) inside a namespace
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <cstddef>
#include <sys/mman.h>
#include <unistd.h>
#include "simd16.h"
#define CHESSICAL_BODY 1
#define CHESSICAL_PEXT 1
#define CHESSICAL_AVX2 1
#ifndef ENGINE_FILE
#define ENGINE_FILE "work/body.cpp"
#endif
extern const char CHESSICAL_NETWORK[];
namespace eng {
#include ENGINE_FILE
}
