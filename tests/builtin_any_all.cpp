#include "utest.hpp"

/* any() and all() for vectors: none, one, all but one and all of the parts are negative */
static void builtin_any_all(void) {
  const size_t items = 64, numbers = items * 16;
  for (const std::string type : {"char", "short", "int", "long"}) {
    const size_t size = type == "char" ? 1 : type == "short" ? 2 : type == "int" ? 4 : 8;
    std::vector<cl_uchar> in(numbers * size, 1);
    std::vector<cl_int> out(items * 6);
    for (size_t i = 0; i < numbers; i++) {
      const size_t item = i / 16, part = i % 16;
      const bool chosen = part == item / 4;
      if (item % 4 == 3 || (item % 4 == 1 && chosen) || (item % 4 == 2 && !chosen)) in[i * size + size - 1] = 0x81;
    }
    OCL_CREATE_KERNEL_FROM_FILE("builtin_any_all", ("any_all_" + type).c_str());
    OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, in.size(), in.data());
    OCL_CREATE_BUFFER(buf[1], 0, out.size() * sizeof(cl_int), NULL);
    OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
    OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
    globals[0] = items;
    locals[0] = 16;
    OCL_NDRANGE(1);
    OCL_CALL(clEnqueueReadBuffer, queue, buf[1], CL_TRUE, 0, out.size() * sizeof(cl_int), out.data(), 0, NULL, NULL);
    for (size_t i = 0; i < out.size(); i++)
      OCL_ASSERTM(out[i] == 1, type + ", item " + std::to_string(i / 6) + ", number " + std::to_string(i % 6));
    for (int k = 0; k < 2; k++) {
      clReleaseMemObject(buf[k]);
      buf[k] = NULL;
    }
  }
}

MAKE_UTEST_FROM_FUNCTION(builtin_any_all)
