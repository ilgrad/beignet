#include "utest_helper.hpp"

/* Merged stores must not pass other stores to the same memory */
static void compiler_store_order(void)
{
  const size_t n = 64;
  const uint32_t expected[] = {2, 4, 6, 7};

  OCL_CREATE_KERNEL("compiler_store_order");
  OCL_CREATE_BUFFER(buf[0], 0, 4 * n * sizeof(uint32_t), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[0]);
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(0);
  for (size_t i = 0; i < 4 * n; ++i)
    OCL_ASSERT(((uint32_t *)buf_data[0])[i] == expected[i % 4]);
  OCL_UNMAP_BUFFER(0);
}

MAKE_UTEST_FROM_FUNCTION(compiler_store_order);
