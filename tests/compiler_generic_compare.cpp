#include "utest.hpp"

/* The kind of a generic pointer, and comparisons of constant addresses */
static void compiler_generic_compare(void) {
  std::vector<cl_int> out(64 * 12);
  OCL_CALL(cl_kernel_init, "compiler_generic_compare.cl", "compare", "-cl-std=CL3.0");
  OCL_CREATE_BUFFER(buf[0], 0, out.size() * sizeof(cl_int), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  globals[0] = 64;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, out.size() * sizeof(cl_int), out.data(), 0, NULL, NULL);
  for (size_t i = 0; i < out.size(); i++)
    OCL_ASSERTM(out[i] == 1, "item " + std::to_string(i / 12) + ", number " + std::to_string(i % 12));
}

MAKE_UTEST_FROM_FUNCTION(compiler_generic_compare)
