#include "utest.hpp"
#include <vector>

static void compiler_choose_array(void) {
  const int squares[8] = {0, 1, 4, 9, 16, 25, 36, 49}, primes[8] = {2, 3, 5, 7, 11, 13, 17, 19};
  const size_t size = 64, local = 16;
  const int n = 11;
  std::vector<int> out(size);
  OCL_CREATE_KERNEL("compiler_choose_array");
  OCL_CREATE_BUFFER(buf[0], 0, size * sizeof(int), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(n), &n);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &size, &local, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, size * sizeof(int), out.data(), 0, NULL, NULL);
  for (size_t item = 0; item < size; item++) {
    const int id = item % local;
    bool use_a = true, use_squares = true;
    int sum = 0;
    for (int i = 0; i < n; i++) {
      const int place = (id + i) & 15;
      sum = sum * 3 + (use_a ? place * 3 + 1 : place * 5 + 2) + (use_squares ? squares : primes)[i & 7];
      use_a = (i + id) & 1;
      use_squares = (i ^ id) & 2;
    }
    OCL_ASSERT(out[item] == sum);
  }
}

MAKE_UTEST_FROM_FUNCTION(compiler_choose_array)
