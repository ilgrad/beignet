#include "utest.hpp"
#include <algorithm>
#include <bit>

/* The work items leave the inner loop at different times, and it has a part that the compiler may place after the way
   out. The items that wait outside must keep their values while the others go on. */
static void compiler_loop_exit_order(void) {
  const uint32_t n = 256, z = 2654435761u;
  std::vector<uint32_t> x(n), y(n), result(n * 4);
  uint32_t seed = 1;
  for (uint32_t i = 0; i < n; ++i) {
    x[i] = seed = seed * 1664525 + 1013904223;
    y[i] = seed = seed * 1664525 + 1013904223;
    if (i % 3 == 0) y[i] &= 31;
  }
  OCL_CREATE_KERNEL("compiler_loop_exit_order");
  OCL_CREATE_BUFFER(buf[0], 0, result.size() * 4, NULL);
  OCL_CREATE_BUFFER(buf[1], CL_MEM_COPY_HOST_PTR, n * 4, x.data());
  OCL_CREATE_BUFFER(buf[2], CL_MEM_COPY_HOST_PTR, n * 4, y.data());
  for (cl_uint i = 0; i < 3; ++i) OCL_SET_ARG(i, sizeof(cl_mem), &buf[i]);
  OCL_SET_ARG(3, sizeof(z), &z);
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, result.size() * 4, result.data(), 0, NULL, NULL);

  for (uint32_t i = 0; i < n; ++i) {
    uint32_t a = x[i], b = y[i], c = z, d = i * z, u = z;
    if (std::max(y[a & 255], 1u) == a)
      u ^= a;
    else {
      for (uint32_t t = 0; t < 7; t++) {
        a++;
        for (uint32_t steps = 0, m = 0;;) {
          if (steps++ < (d & 15)) {
            b = a - std::countl_zero(b) < a;
            continue;
          }
          d ^= (b & 15) * z;
          if (++m > 3) break;
        }
      }
      for (uint32_t steps = 0; steps < (b & 15); steps++) c ^= (b & 15) * z;
    }
    OCL_ASSERT(result[i * 4] == a + u);
    OCL_ASSERT(result[i * 4 + 2] == (c ^ 2));
  }
}

MAKE_UTEST_FROM_FUNCTION(compiler_loop_exit_order)
