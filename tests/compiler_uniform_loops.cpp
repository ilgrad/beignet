#include "utest.hpp"
#include <array>
#include <utility>

namespace {
constexpr uint32_t size = 1024;
using Result = std::pair<uint32_t, uint32_t>;

/* The same as in compiler_uniform_loops.cl */
Result restart(uint32_t id, uint32_t x) {
  uint32_t a = id, b = 0;
  for (uint32_t m = 0; m < 3; m++) {
    for (uint32_t n = 1; n <= (x & 15); n++) a = a * 3 + n;
    b += a;
  }
  return {a, b};
}

Result leave(uint32_t id, uint32_t x) {
  uint32_t a = id, b = 0;
  for (uint32_t n = 0; n < 20; n++) {
    a = a * 5 + n;
    if (n == (x & 31)) break;
    if ((x + n) % 3 != 0)
      for (uint32_t m = 0; m < n; m += 2) b += a ^ m;
  }
  return {a, b};
}

Result way(uint32_t id, uint32_t x) {
  uint32_t a = id, b = 0, last = 7;
  for (uint32_t n = 0; n < 9; n++)
    if ((x >> n) & 1) {
      a += n * (n + 1) * (2 * n + 1) / 6;
      last = n;
    } else
      b += last;
  return {a, b + last};
}

void check(const char *name, Result (*expected)(uint32_t, uint32_t)) {
  OCL_CREATE_KERNEL_FROM_FILE("compiler_uniform_loops", name);
  std::array<uint32_t, size> in;
  for (uint32_t i = 0; i < size; i++) in[i] = i * 2654435761u >> 9;
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, sizeof(in), in.data());
  OCL_CREATE_BUFFER(buf[1], 0, 2 * sizeof(in), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  globals[0] = size;
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, globals, NULL, 0, NULL, NULL);
  OCL_MAP_BUFFER(1);
  const uint32_t *out = (const uint32_t *)buf_data[1];
  for (uint32_t id = 0; id < size; id++) OCL_ASSERT(Result(out[2 * id], out[2 * id + 1]) == expected(id, in[id]));
  OCL_UNMAP_BUFFER(1);
}

void compiler_uniform_loops_restart(void) { check("compiler_uniform_loops_restart", restart); }
void compiler_uniform_loops_leave(void) { check("compiler_uniform_loops_leave", leave); }
void compiler_uniform_loops_way(void) { check("compiler_uniform_loops_way", way); }
} // namespace

MAKE_UTEST_FROM_FUNCTION(compiler_uniform_loops_restart);
MAKE_UTEST_FROM_FUNCTION(compiler_uniform_loops_leave);
MAKE_UTEST_FROM_FUNCTION(compiler_uniform_loops_way);
