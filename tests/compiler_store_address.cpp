#include "utest.hpp"

/* An address that is written to memory does not change where it is written */
static void compiler_store_address(void) {
  const size_t items = 64, group = 16;
  std::vector<cl_uint> out(items * 4, 0xdeadbeef);
  OCL_CREATE_KERNEL("compiler_store_address");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, out.size() * sizeof(cl_uint), out.data());
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, group * sizeof(cl_int), NULL);
  globals[0] = items;
  locals[0] = group;
  OCL_NDRANGE(1);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, out.size() * sizeof(cl_uint), out.data(), 0, NULL, NULL);
  for (size_t i = 0; i < items; i++) {
    const cl_uint *item = &out[i * 4], *first = &out[i / group * group * 4];
    OCL_ASSERTM(item[0] % 4 == 0 && item[1] == item[0] + 4, "private memory, item " + std::to_string(i));
    OCL_ASSERTM(item[2] == first[2] + i % group * sizeof(cl_int), "local memory, item " + std::to_string(i));
    OCL_ASSERTM(item[3] == item[1], "atomic function, item " + std::to_string(i));
  }
}

MAKE_UTEST_FROM_FUNCTION(compiler_store_address)
