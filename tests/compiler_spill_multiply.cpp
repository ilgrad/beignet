#include <string.h>
#include "utest.hpp"

/* More products than registers: they have to be whole when they are stored. */
static void compiler_spill_multiply(void) {
  const uint32_t n = 64, width = 16, products = 12;

  OCL_CREATE_KERNEL("compiler_spill_multiply");
  OCL_CREATE_BUFFER(buf[0], 0, (n + 1) * width * sizeof(uint32_t), NULL);
  OCL_CREATE_BUFFER(buf[1], 0, n * width * sizeof(uint32_t), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  std::vector<uint32_t> src((n + 1) * width);
  uint32_t seed = 1;
  for (uint32_t &x : src) {
    seed = seed * 1664525u + 1013904223u;
    x = seed ^ seed >> 15;
  }
  OCL_MAP_BUFFER(0);
  memcpy(buf_data[0], src.data(), src.size() * sizeof(uint32_t));
  OCL_UNMAP_BUFFER(0);
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(1);
  for (uint32_t i = 0; i < n * width; ++i) {
    uint32_t v[products], sum = 0;
    for (uint32_t j = 0; j < products; ++j) v[j] = src[i] * (src[i + width] + j);
    for (uint32_t j = 0; j < products; ++j) sum = (sum ^ v[(j * 5 + 3) % products]) * v[j];
    OCL_ASSERT(((uint32_t *)buf_data[1])[i] == sum);
  }
  OCL_UNMAP_BUFFER(1);
}

MAKE_UTEST_FROM_FUNCTION(compiler_spill_multiply)
