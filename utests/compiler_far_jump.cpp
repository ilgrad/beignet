#include "utest_helper.hpp"

static uint64_t next(uint64_t &seed)
{
  seed = seed * 6364136223846793005ull + 1442695040888963407ull;
  return seed ^ (seed >> 32);
}

static void compiler_far_jump(void)
{
  const uint32_t n = 64;

  OCL_CREATE_KERNEL_FROM_FILE("compiler_far_jump", "compiler_far_jump");
  OCL_CREATE_BUFFER(buf[0], 0, 2 * n * sizeof(uint64_t), NULL);
  OCL_CREATE_BUFFER(buf[1], 0, 2 * n * sizeof(uint64_t), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  std::vector<uint64_t> src(2 * n);
  uint64_t seed = 1;
  for (uint64_t &x : src)
    x = next(seed);
  OCL_MAP_BUFFER(0);
  OCL_MAP_BUFFER(1);
  for (uint32_t i = 0; i < 2 * n; ++i) {
    ((uint64_t *)buf_data[0])[i] = 77;
    ((uint64_t *)buf_data[1])[i] = src[i];
  }
  OCL_UNMAP_BUFFER(0);
  OCL_UNMAP_BUFFER(1);
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(0);
  for (uint32_t i = 0; i < n; ++i) {
    uint64_t v = src[i * 2], w = src[i * 2 + 1], mark = 77;
    uint32_t count = 0;
    for (int j = 0; j < (int)(w >> 60); ++j) {
      if (v & 1) {
        if (w & 2) { v += 3; continue; }
        if (v & 4) break;
        mark = 5;
      }
      for (uint32_t k = 1; k <= 384; ++k)
        v = v / ((w & 63) + (k & 7) + 1) + (v ^ w);
      if (v & 2) continue;
      count++;
      if (v & 8) break;
      v ^= count;
    }
    OCL_ASSERT(((uint64_t *)buf_data[0])[i * 2] == v + count);
    OCL_ASSERT(((uint64_t *)buf_data[0])[i * 2 + 1] == mark);
  }
  OCL_UNMAP_BUFFER(0);
}

MAKE_UTEST_FROM_FUNCTION(compiler_far_jump);

static void compiler_far_if(void)
{
  const uint32_t n = 64;

  OCL_CREATE_KERNEL_FROM_FILE("compiler_far_jump", "compiler_far_if");
  OCL_CREATE_BUFFER(buf[0], 0, n * sizeof(uint64_t), NULL);
  OCL_CREATE_BUFFER(buf[1], 0, 2 * n * sizeof(uint64_t), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  std::vector<uint64_t> src(2 * n);
  uint64_t seed = 3;
  for (uint64_t &x : src)
    x = next(seed);
  OCL_MAP_BUFFER(1);
  for (uint32_t i = 0; i < 2 * n; ++i)
    ((uint64_t *)buf_data[1])[i] = src[i];
  OCL_UNMAP_BUFFER(1);
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(0);
  for (uint32_t i = 0; i < n; ++i) {
    uint64_t v = src[i * 2], w = src[i * 2 + 1];
    if (w & 1)
      for (uint32_t k = 1; k <= 384; ++k)
        v = v / ((w & 63) + (k & 7) + 1) + (v ^ w);
    v = (v & 2) ? v + 3 : v ^ 5;
    OCL_ASSERT(((uint64_t *)buf_data[0])[i] == v);
  }
  OCL_UNMAP_BUFFER(0);
}

MAKE_UTEST_FROM_FUNCTION(compiler_far_if);

static void compiler_long_to_float_branch(void)
{
  const uint32_t n = 256;

  OCL_CREATE_KERNEL_FROM_FILE("compiler_far_jump", "compiler_long_to_float_branch");
  OCL_CREATE_BUFFER(buf[0], 0, n * sizeof(float), NULL);
  OCL_CREATE_BUFFER(buf[1], 0, n * sizeof(int64_t), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  std::vector<int64_t> src(n);
  uint64_t seed = 5;
  for (uint32_t i = 0; i < n; ++i)
    src[i] = (int64_t)next(seed) >> (i % 60);
  OCL_MAP_BUFFER(1);
  for (uint32_t i = 0; i < n; ++i)
    ((int64_t *)buf_data[1])[i] = src[i];
  OCL_UNMAP_BUFFER(1);
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(0);
  for (uint32_t i = 0; i < n; ++i)
  {
    float f = (float)(i + 1);
    if (src[i] & 1) {
      f = (float)src[i];
      if (src[i] & 2)
        f += (float)(src[i] >> 2);
    }
    OCL_ASSERT(((float *)buf_data[0])[i] == f);
  }
  OCL_UNMAP_BUFFER(0);
}

MAKE_UTEST_FROM_FUNCTION(compiler_long_to_float_branch);
