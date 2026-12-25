#include <cmath>
#include "utest_helper.hpp"

static void check(const char *options, bool fast)
{
  float tiny = 0x1p-130f, big = 1.f;
  int k = 0x7fffff;

  OCL_CALL(cl_kernel_init, "builtin_float_special.cl", "builtin_float_special", SOURCE, options);
  OCL_CREATE_BUFFER(buf[0], 0, 16 * sizeof(float), NULL);
  OCL_CREATE_BUFFER(buf[1], 0, 16 * sizeof(int), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_SET_ARG(2, sizeof(float), &tiny);
  OCL_SET_ARG(3, sizeof(float), &big);
  OCL_SET_ARG(4, sizeof(int), &k);
  globals[0] = locals[0] = 1;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(0);
  OCL_MAP_BUFFER(1);
  const float *f = (float *)buf_data[0];
  const int *n = (int *)buf_data[1];
  auto near = [](float a, double b, double eps) { return std::fabs(a - b) <= eps * std::fabs(b); };
  if (!fast) {                       /* no NaN and no infinity there */
    OCL_ASSERT(f[0] == 0.f);
    OCL_ASSERT(f[1] == .5f && n[0] == -129);
    OCL_ASSERT(n[1] == 1);
    OCL_ASSERT(n[4] == 0);
  }
  const double eps = fast ? 1e-4 : 1e-6;
  OCL_ASSERT(near(f[2], 48.5203026, eps));
  OCL_ASSERT(near(f[3], 0x1p40, eps));
  OCL_ASSERT(near(f[4], -2, eps));
  OCL_ASSERT(f[5] == 3.f);
  OCL_ASSERT(near(f[6], -1, eps));
  OCL_ASSERT(near(f[7], -11.3305399, eps));
  OCL_ASSERT(f[8] == 4.f);
  OCL_ASSERT(n[2] == 0x00080000);
  OCL_ASSERT(n[3] == (int)0x80080000);
  OCL_ASSERT(n[5] == 0);
  OCL_ASSERT(n[6] == (int)(0x7fffffu * 0x7fffffu + 0x7fffffu));
  OCL_ASSERT(n[7] == 153);
  OCL_ASSERT(n[8] == 3);
  OCL_UNMAP_BUFFER(0);
  OCL_UNMAP_BUFFER(1);
}

static void builtin_float_special(void)
{
  check("", false);
}

static void builtin_float_special_fast(void)
{
  check("-cl-fast-relaxed-math", true);
}

MAKE_UTEST_FROM_FUNCTION(builtin_float_special);
MAKE_UTEST_FROM_FUNCTION(builtin_float_special_fast);
