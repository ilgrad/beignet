/* Data in the constant address space: pointers in tables, packed structs, alignment */
#include "utest.hpp"

static void compiler_constant_tables(void) {
  static const char source[] = R"(
    constant int a[] = {1, 2, 3, 4}, b[] = {50, 60, 70, 80}, c[] = {900, 1000, 1100, 1200};
    constant int *constant table[] = {a, b + 1, c + 2, b};
    typedef struct __attribute__((packed)) { char kind; int value; short small; } packed;
    constant packed list[] = {{1, 100000, 7}, {2, -200000, -8}, {3, 300000, 9}, {4, -400000, -10}};
    constant int far __attribute__((aligned(64))) = 77;
    kernel void f(global int *o) {
      int i = get_global_id(0), k = i & 3;
      o[i * 4] = table[k][i & 1];
      o[i * 4 + 1] = list[k].kind + list[k].value + list[k].small;
      o[i * 4 + 2] = far + i;
      o[i * 4 + 3] = (int)((size_t)&far % 64) + (int)sizeof(packed);
    })";
  const int first[4][2] = {{1, 2}, {60, 70}, {1100, 1200}, {50, 60}}, second[4] = {100008, -200006, 300012, -400006};
  const size_t n = 32;
  std::vector<cl_int> out(4 * n);

  OCL_CALL(cl_kernel_from_source, source, "f");
  OCL_CREATE_BUFFER(buf[0], 0, 4 * n * sizeof(cl_int), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &n, NULL, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, 4 * n * sizeof(cl_int), out.data(), 0, NULL, NULL);
  for (size_t i = 0; i < n; i++) {
    OCL_ASSERT(out[4 * i] == first[i & 3][i & 1]);
    OCL_ASSERT(out[4 * i + 1] == second[i & 3]);
    OCL_ASSERT(out[4 * i + 2] == cl_int(77 + i));
    OCL_ASSERT(out[4 * i + 3] == 7);
  }
}
MAKE_UTEST_FROM_FUNCTION(compiler_constant_tables)

/* Beignet does not support double: a clear error instead of wrong results */
static void compiler_no_double(void) {
  const char *source = "kernel void f(global float *o) { double x = o[0]; o[1] = x * 3; }";
  std::vector<char> log(10000);
  OCL_CALL2(clCreateProgramWithSource, program, ctx, 1, &source, NULL);
  OCL_ASSERT(clBuildProgram(program, 1, &device, "", NULL, NULL) == CL_BUILD_PROGRAM_FAILURE);
  OCL_CALL(clGetProgramBuildInfo, program, device, CL_PROGRAM_BUILD_LOG, log.size(), log.data(), NULL);
  OCL_ASSERT(strstr(log.data(), "double"));
}
MAKE_UTEST_FROM_FUNCTION(compiler_no_double)
