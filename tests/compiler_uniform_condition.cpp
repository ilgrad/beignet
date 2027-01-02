#include "utest.hpp"
#include <vector>

/* The branches of a thread use the flag of a comparison. It has to be ready for all of its items */
static void compiler_uniform_condition(void) {
  const size_t size = 65536, local = 16;
  const cl_int n = 128;
  const cl_float end = 3, m = 1.5f;
  std::vector<cl_float> in(n);
  std::vector<cl_int> out(size);
  for (cl_int i = 0; i < n; i++) in[i] = 0.5f + i / 128.f;
  OCL_CREATE_KERNEL("compiler_uniform_condition");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, n * sizeof(cl_float), in.data());
  OCL_CREATE_BUFFER(buf[1], 0, size * sizeof(cl_int), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_SET_ARG(2, sizeof(n), &n);
  OCL_SET_ARG(3, sizeof(end), &end);
  OCL_SET_ARG(4, sizeof(m), &m);
  for (int run = 0; run < 4; run++) {
    OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &size, &local, 0, NULL, NULL);
    OCL_CALL(clEnqueueReadBuffer, queue, buf[1], CL_TRUE, 0, size * sizeof(cl_int), out.data(), 0, NULL, NULL);
    // 3 rounds of the inner loop for each i, and i & 7 is 0, 1 or 2 in 48 of 128 cases
    for (size_t item = 0; item < size; item++) OCL_ASSERT(out[item] == 3 * n + 16 * 48);
  }
}

MAKE_UTEST_FROM_FUNCTION(compiler_uniform_condition)
