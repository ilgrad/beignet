#include "utest_helper.hpp"

static uint32_t sub_sat(uint32_t a, uint32_t b) { return a > b ? a - b : 0; }

static void compiler_sub_sat_const(void)
{
  const uint32_t n = 64, loops = 3;

  OCL_CREATE_KERNEL("compiler_sub_sat_const");
  OCL_CREATE_BUFFER(buf[0], 0, 2 * n * sizeof(uint32_t), NULL);
  OCL_CREATE_BUFFER(buf[1], 0, n * sizeof(uint32_t), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_SET_ARG(2, sizeof(uint32_t), &loops);
  OCL_MAP_BUFFER(1);
  for (uint32_t i = 0; i < n; ++i)
    ((uint32_t *)buf_data[1])[i] = i * 67108879u;
  OCL_UNMAP_BUFFER(1);
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(0);
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t x = i * 67108879u;
    uint32_t sum = 0;
    for (uint32_t j = 0; j < loops; ++j)
      sum ^= sub_sat(x + j, 252044008u);
    OCL_ASSERT(((uint32_t *)buf_data[0])[i * 2] == sub_sat(x, 1793296366u));
    OCL_ASSERT(((uint32_t *)buf_data[0])[i * 2 + 1] == sum);
  }
  OCL_UNMAP_BUFFER(0);
}

MAKE_UTEST_FROM_FUNCTION(compiler_sub_sat_const);
