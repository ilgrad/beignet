#include "utest.hpp"
#include <algorithm>
#include <bit>

static const uint32_t n = 256, z = 2654435761u;
static std::vector<uint32_t> x(n), y(n), result(n * 4);

static void run(const char *kernel_name) {
  uint32_t seed = 1;
  for (uint32_t i = 0; i < n; ++i) {
    x[i] = seed = seed * 1664525 + 1013904223;
    y[i] = seed = seed * 1664525 + 1013904223;
    if (i % 3 == 0) y[i] &= 31;
  }
  OCL_CREATE_KERNEL_FROM_FILE("compiler_loop_exit_order", kernel_name);
  OCL_CREATE_BUFFER(buf[0], 0, result.size() * 4, NULL);
  OCL_CREATE_BUFFER(buf[1], CL_MEM_COPY_HOST_PTR, n * 4, x.data());
  OCL_CREATE_BUFFER(buf[2], CL_MEM_COPY_HOST_PTR, n * 4, y.data());
  for (cl_uint i = 0; i < 3; ++i) OCL_SET_ARG(i, sizeof(cl_mem), &buf[i]);
  OCL_SET_ARG(3, sizeof(z), &z);
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, result.size() * 4, result.data(), 0, NULL, NULL);
}

/* The work items leave the inner loop at different times, and it has a part that the compiler may place after the way
   out. The items that wait outside must keep their values while the others go on. */
static void compiler_loop_exit_order(void) {
  run("compiler_loop_exit_order");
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

/* The same, but the last choice in the loop has no target right behind it. */
static void compiler_loop_exit_jump(void) {
  run("compiler_loop_exit_jump");
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t d = i * z;
    OCL_ASSERT(result[i * 4] == x[i] + z + 2 * x[1] * 338817553u);
    OCL_ASSERT(result[i * 4 + 2] == (((d & 15) * z) ^ 2));
    OCL_ASSERT(result[i * 4 + 3] == 3 + (d ^ (x[i] & 15) * z));
  }
}

MAKE_UTEST_FROM_FUNCTION(compiler_loop_exit_jump)

/* The two ways out of the loop meet late. Only one of them has the address of the last access to the array. */
static void compiler_loop_exit_goto(void) {
  run("compiler_loop_exit_goto");
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t a = x[i], b = y[i], c = z;
    bool isLeft = false;
    for (uint32_t j = 0; j < 14 && !isLeft; j++) {
      isLeft = (a ? x[i] : z) & 1;
      if (isLeft) break;
      a = (a & 255) * (a & 255);
      b ^= (a & 15) * z;
      c ^= i / ((c & 1023u) | 1u) >> 26;
    }
    if (!isLeft) c ^= (a & 15) == (i & 15) ? a : (a & 15) * z;
    OCL_ASSERT(result[i * 4] == a);
    OCL_ASSERT(result[i * 4 + 1] == b);
    OCL_ASSERT(result[i * 4 + 2] == c);
  }
}

MAKE_UTEST_FROM_FUNCTION(compiler_loop_exit_goto)

/* All work items leave the loop together, from within an "if" with an "else" */
static void compiler_loop_exit_uniform(void) {
  run("compiler_loop_exit_uniform");
  for (uint32_t i = 0; i < n; ++i) {
    OCL_ASSERT(result[i * 4] == z + 2);
    OCL_ASSERT(result[i * 4 + 1] == x[(z + 1) & 255]);
    OCL_ASSERT(result[i * 4 + 2] == (std::popcount(x[i]) ^ z));
    OCL_ASSERT(result[i * 4 + 3] == y[i] + 1);
  }
}

MAKE_UTEST_FROM_FUNCTION(compiler_loop_exit_uniform)
