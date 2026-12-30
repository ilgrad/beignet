#include "utest.hpp"

void compiler_volatile(void) {
  // Setup kernel and buffers
  OCL_CREATE_KERNEL("compiler_volatile");
}

MAKE_UTEST_FROM_FUNCTION(compiler_volatile)

/* 1024 bytes, the largest allowed size of all arguments */
static void compiler_volatile_arguments(void) {
  const uint32_t n = 255;
  std::string arguments, body;
  for (uint32_t i = 0; i < n; i++) {
    const std::string name = "a" + std::to_string(i);
    arguments += ", volatile " + std::string(i % 2 ? "int " : "float ") + name;
    body += " o[" + std::to_string(i) + "] = " + name + ";";
  }
  OCL_CALL(cl_kernel_from_source, "kernel void f(global int *o" + arguments + ") {" + body + " }", "f");
  OCL_CREATE_BUFFER(buf[0], 0, n * sizeof(cl_int), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  for (uint32_t i = 0; i < n; i++) {
    const cl_int number = i * 1001;
    const cl_float real = number;
    OCL_SET_ARG(i + 1, 4, i % 2 ? (const void *)&number : &real);
  }
  globals[0] = locals[0] = 1;
  OCL_NDRANGE(1);
  std::vector<cl_int> result(n);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, n * sizeof(cl_int), result.data(), 0, NULL, NULL);
  for (uint32_t i = 0; i < n; i++) OCL_ASSERT(result[i] == cl_int(i * 1001));
}

MAKE_UTEST_FROM_FUNCTION(compiler_volatile_arguments)
