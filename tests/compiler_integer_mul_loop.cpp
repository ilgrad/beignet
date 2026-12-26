#include "utest.hpp"

/* A SIMD16 32-bit multiplication is written in two halves. The register
   allocator once counted the free space before it twice, and values that were
   alive at the same time got the same register. */
static void compiler_integer_mul_loop(void) {
  const uint32_t n = 1024;
  OCL_CREATE_KERNEL("compiler_integer_mul_loop");
  for (uint32_t i = 0; i < 3; ++i) {
    OCL_CREATE_BUFFER(buf[i], 0, n * sizeof(uint32_t), NULL);
    OCL_SET_ARG(i, sizeof(cl_mem), &buf[i]);
  }
  OCL_MAP_BUFFER(1);
  OCL_MAP_BUFFER(2);
  for (uint32_t i = 0; i < n; ++i) {
    ((uint32_t *)buf_data[1])[i] = i * 2654435761u + 1;
    ((uint32_t *)buf_data[2])[i] = i * 40503u * 2 + 1;
  }
  OCL_UNMAP_BUFFER(1);
  OCL_UNMAP_BUFFER(2);

  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);

  OCL_MAP_BUFFER(0);
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t x = i * 2654435761u + 1;
    const uint32_t y = i * 40503u * 2 + 1;
    for (int k = 0; k < 256; k++) {
      x ^= x << 13;
      x ^= x >> 17;
      x ^= x << 5;
      x *= y;
    }
    OCL_ASSERT(((uint32_t *)buf_data[0])[i] == x);
  }
  OCL_UNMAP_BUFFER(0);
}

MAKE_UTEST_FROM_FUNCTION(compiler_integer_mul_loop)
