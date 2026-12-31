#include "utest.hpp"

/* Programs may use the same memory with different types, unless they are built with -cl-strict-aliasing */
static void compiler_type_aliasing(void) {
  const size_t n = 16;

  OCL_CREATE_KERNEL("compiler_type_aliasing");
  OCL_CREATE_BUFFER(buf[0], 0, n * sizeof(int64_t), NULL);
  OCL_CREATE_BUFFER(buf[1], 0, n * sizeof(int32_t), NULL);
  for (int i = 0; i < 2; ++i) {
    OCL_MAP_BUFFER(i);
    memset(buf_data[i], 0, n * (i == 0 ? sizeof(int64_t) : sizeof(int32_t)));
    OCL_UNMAP_BUFFER(i);
    OCL_SET_ARG(i, sizeof(cl_mem), &buf[i]);
  }
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(1);
  for (size_t i = 0; i < n; ++i) OCL_ASSERT(((int32_t *)buf_data[1])[i] == 4);
  OCL_UNMAP_BUFFER(1);
}

MAKE_UTEST_FROM_FUNCTION(compiler_type_aliasing)
