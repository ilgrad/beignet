#include "utest.hpp"
#include <vector>

static void compiler_local_memory_all(void) {
  const size_t size = 512, local = 128;
  std::vector<cl_uint> out(size);
  OCL_CREATE_KERNEL("compiler_local_memory_all");
  OCL_CREATE_BUFFER(buf[0], 0, size * sizeof(cl_uint), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &size, &local, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, size * sizeof(cl_uint), out.data(), 0, NULL, NULL);
  for (size_t item = 0; item < size; item++) {
    cl_uint sum = 0;
    for (cl_uint i = (item % local + 1) % local; i < 8192; i += local)
      sum = sum * 5 + ((i * 3 + cl_uint(item / local)) ^ (8191 - i) ^ 0x5a5a);
    OCL_ASSERT(out[item] == sum);
  }
}

MAKE_UTEST_FROM_FUNCTION(compiler_local_memory_all)
