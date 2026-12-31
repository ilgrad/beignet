#include <string.h>
#include "utest.hpp"

typedef __int128 int128;
typedef unsigned __int128 uint128;

template <typename T> static T rot(T x, T y) {
  const unsigned w = sizeof(T) * 8, s = y & (w - 1);
  return s ? T(T(x << s) | T(x >> (w - s))) : x;
}

static int sat(int64_t v) { return v > INT32_MAX ? INT32_MAX : v < INT32_MIN ? INT32_MIN : (int)v; }

static void compiler_integer_edges(void) {
  static const uint64_t edges[] = {0,
                                   1,
                                   2,
                                   7,
                                   0x7f,
                                   0x80,
                                   0xff,
                                   0x7fff,
                                   0x8000,
                                   0xffff,
                                   0x7fffffff,
                                   0x80000000,
                                   0x80000001,
                                   0xffffffff,
                                   0x100000000ull,
                                   0x7fffffffffffffffull,
                                   0x8000000000000000ull,
                                   0x8000000080000000ull,
                                   0xffffffff80000000ull,
                                   0xffffffffffffffffull,
                                   0x0123456789abcdefull,
                                   0xfedcba9876543210ull,
                                   0x80000001fffffffeull,
                                   0xfffffffe80000001ull};
  const uint32_t m = sizeof(edges) / sizeof(edges[0]), n = (m * m + 15) / 16 * 16, results = 24;
  const int bound = 3;

  OCL_CREATE_KERNEL("compiler_integer_edges");
  OCL_CREATE_BUFFER(buf[0], 0, n * results * sizeof(uint64_t), NULL);
  OCL_CREATE_BUFFER(buf[1], 0, (2 * n + 4) * sizeof(uint64_t), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_SET_ARG(2, sizeof(int), &bound);
  std::vector<uint64_t> src(2 * n + 4);
  for (uint32_t i = 0; i < src.size() / 2; ++i) {
    src[i * 2] = edges[i % m];
    src[i * 2 + 1] = edges[i / m % m];
  }
  OCL_MAP_BUFFER(1);
  memcpy(buf_data[1], src.data(), src.size() * sizeof(uint64_t));
  OCL_UNMAP_BUFFER(1);
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(0);
  for (uint32_t i = 0; i < n; ++i) {
    const uint64_t a = src[i * 2], b = src[i * 2 + 1];
    const int64_t la = a, lb = b;
    const int x = (int)a, y = (int)b;
    const int64_t lx = x, ly = y;
    uint64_t want[results] = {0};
    if (int(i % 5) < bound) {
      uint64_t clz = a;
      for (int j = 0; j < y % 4; ++j) clz = clz ? __builtin_clzll(clz) : 64;
      const uint64_t values[results] = {
          (uint32_t)((lx + ly) >> 1),
          (uint32_t)((lx + ly + 1) >> 1),
          ((uint64_t)(uint32_t)x + (uint32_t)y + 1) >> 1,
          (uint64_t)(((int128)la + lb) >> 1),
          (uint64_t)(((int128)la + lb + 1) >> 1),
          (uint64_t)(((uint128)a + b + 1) >> 1),
          (uint32_t)(lx > ly ? lx - ly : ly - lx),
          la > lb ? a - b : b - a,
          rot((uint8_t)x, (uint8_t)y),
          rot((uint16_t)x, (uint16_t)y),
          rot((uint32_t)x, (uint32_t)y),
          rot(a, b),
          (uint32_t)(((uint32_t)x << 16) | (uint16_t)y),
          (uint16_t)(((uint8_t)x << 8) | (uint8_t)y),
          (uint64_t)(((int128)la * lb) >> 64),
          (uint64_t)(((uint128)a * b) >> 64),
          0,
          (uint32_t)sat(lx - ly),
          (uint32_t)sat((int64_t)(int32_t)(lx < 0 ? 0u - (uint32_t)x : x) + (int32_t)(ly < 0 ? 0u - (uint32_t)y : y)),
          (uint64_t)((int32_t)(lx < 0 ? 0u - (uint32_t)x : x) > y),
          clz,
          (uint64_t)((src[i + 2] & 1) ? 5 : 7),
          (uint32_t)(y != 3 ? -1 : 0),
          (uint64_t)(((int128)la * lb) >> 64) + a,
      };
      memcpy(want, values, sizeof(want));
    }
    for (uint32_t j = 0; j < results; ++j) {
      const uint64_t got = ((uint64_t *)buf_data[0])[i * results + j];
      if (got != want[j])
        printf("\nresult %u of 0x%llx, 0x%llx: 0x%llx instead of 0x%llx\n", j, (unsigned long long)a,
               (unsigned long long)b, (unsigned long long)got, (unsigned long long)want[j]);
      OCL_ASSERT(got == want[j]);
    }
  }
  OCL_UNMAP_BUFFER(0);
}

MAKE_UTEST_FROM_FUNCTION(compiler_integer_edges)
