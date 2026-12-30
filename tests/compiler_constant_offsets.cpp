#include "utest.hpp"

static void compiler_constant_offsets(void) {
  const int rows = 48, part[8] = {2, 1, 3, 0, 1, 1, 0, 2};
  std::vector<cl_int> in(rows * 4), out(rows, -1);
  for (int i = 0; i < rows * 4; i++) in[i] = 1000 + i;
  OCL_CREATE_KERNEL("compiler_constant_offsets");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, in.size() * sizeof(cl_int), in.data());
  OCL_CREATE_BUFFER(buf[1], CL_MEM_COPY_HOST_PTR, out.size() * sizeof(cl_int), out.data());
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  globals[0] = 16;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[1], CL_TRUE, 0, out.size() * sizeof(cl_int), out.data(), 0, NULL, NULL);
  for (int i = 0; i < rows; i++) OCL_ASSERTM(out[i] == in[i * 4 + part[i % 8]], "row " + std::to_string(i));
}

MAKE_UTEST_FROM_FUNCTION(compiler_constant_offsets)
