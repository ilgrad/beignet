#include <string.h>
#include "utest_helper.hpp"

static uint32_t next(uint32_t &seed) { return seed = seed * 1664525u + 1013904223u; }

static void compiler_vector_casts(void)
{
  const uint32_t n = 32, in = 128, out = 176;

  OCL_CREATE_KERNEL_FROM_FILE("compiler_vector_casts", "compiler_vector_casts");
  OCL_CREATE_BUFFER(buf[0], 0, n * out, NULL);
  OCL_CREATE_BUFFER(buf[1], 0, n * in, NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  std::vector<uint8_t> src(n * in);
  uint32_t seed = 1;
  for (uint8_t &x : src)
    x = next(seed) >> 24;
  OCL_MAP_BUFFER(1);
  memcpy(buf_data[1], src.data(), src.size());
  OCL_UNMAP_BUFFER(1);
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(0);
  static const int order[16] = { 0, 15, 1, 14, 2, 13, 3, 12, 4, 11, 5, 10, 6, 9, 7, 8 };
  for (uint32_t i = 0; i < n; ++i) {
    const uint8_t *s = &src[i * in], *d = (uint8_t *)buf_data[0] + i * out;
    for (int j = 0; j < 16; ++j)
      OCL_ASSERT(memcmp(d + j * 8, s + order[j] * 8, 8) == 0);
    int16_t part[8];
    memcpy(part, s + 5 * 8, 16);
    part[i & 7] = 1234;
    OCL_ASSERT(memcmp(d + 144, part, 16) == 0);
    OCL_ASSERT(d[128] == s[9 * 8 + (i & 15)]);
    OCL_ASSERT(d[129] == s[3 * 8 + 5]);
    OCL_ASSERT(d[130] == s[2 * 8 + 7]);
  }
  OCL_UNMAP_BUFFER(0);
}

MAKE_UTEST_FROM_FUNCTION(compiler_vector_casts);

static void compiler_spilled_select(void)
{
  const uint32_t n = 32, words = (n + 8) * 16;

  OCL_CREATE_KERNEL_FROM_FILE("compiler_vector_casts", "compiler_spilled_select");
  OCL_CREATE_BUFFER(buf[0], 0, n * 32 * sizeof(int64_t), NULL);
  OCL_CREATE_BUFFER(buf[1], 0, words * sizeof(int64_t), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  std::vector<int64_t> src(words);
  uint32_t seed = 7;
  for (int64_t &x : src) {
    const uint64_t high = next(seed);
    x = (high << 32) | next(seed);
  }
  OCL_MAP_BUFFER(1);
  memcpy(buf_data[1], src.data(), words * sizeof(int64_t));
  OCL_UNMAP_BUFFER(1);
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(0);
  for (uint32_t i = 0; i < n; ++i) {
    const int64_t *a = &src[(8 + i) * 3], *b = &src[(1 + i) * 16], *c = &src[i * 16];
    const int64_t *out = (int64_t *)buf_data[0] + i * 32;
    const bool q = a[2] > c[15], r = a[1] > c[14];
    for (int j = 0; j < 16; ++j) {
      const uint64_t x = b[j], y = c[j];
      uint64_t d = q ? y + x : y ^ x, e = r ? y - x : y | x, f = q ? x - 76 : y & x;
      d = r ? d - f : d + e;
      e = q ? e ^ d : e - f;
      f = r ? f + e : f ^ d;
      OCL_ASSERT((uint64_t)out[j] == (d ^ x));
      OCL_ASSERT((uint64_t)out[16 + j] == e - f);
    }
  }
  OCL_UNMAP_BUFFER(0);
}

MAKE_UTEST_FROM_FUNCTION(compiler_spilled_select);
