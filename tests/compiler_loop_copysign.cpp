#include <math.h>
#include "utest.hpp"

/* The compiler did not come to an end */
static void compiler_loop_copysign(void) {
  const int n = 32, last = 3;

  OCL_CREATE_KERNEL("compiler_loop_copysign");
  OCL_CREATE_BUFFER(buf[0], 0, n * 2 * sizeof(float), NULL);
  OCL_CREATE_BUFFER(buf[1], 0, (n + last) * sizeof(float), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_SET_ARG(2, sizeof(int), &last);
  float src[n + last];
  for (int i = 0; i < n + last; ++i) src[i] = (i % 3 ? 5.25f : -7.5f) * i;
  OCL_MAP_BUFFER(1);
  for (int i = 0; i < n + last; ++i) ((float *)buf_data[1])[i] = src[i];
  OCL_UNMAP_BUFFER(1);
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(0);
  for (int i = 0; i < n; ++i) {
    const float size = fabsf(src[i + last - 1]);
    OCL_ASSERT(((float *)buf_data[0])[i * 2] == truncf(-0.125f * size));
    OCL_ASSERT(((float *)buf_data[0])[i * 2 + 1] == truncf(0.125f * size));
  }
  OCL_UNMAP_BUFFER(0);
}

MAKE_UTEST_FROM_FUNCTION(compiler_loop_copysign)
