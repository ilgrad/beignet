#include "utest.hpp"

void test_printf(void) {
  // Setup kernel and buffers
  OCL_CREATE_KERNEL("test_printf");
  globals[0] = 16;
  locals[0] = 16;
  globals[1] = 4;
  locals[1] = 4;
  globals[2] = 8;
  locals[2] = 2;

  // Run the kernel on GPU
  OCL_NDRANGE(3);
}

MAKE_UTEST_FROM_FUNCTION(test_printf)

void test_printf_1(void) {
  // Setup kernel and buffers
  OCL_CREATE_KERNEL_FROM_FILE("test_printf", "test_printf_1");
  globals[0] = 1;
  locals[0] = 1;

  // Run the kernel on GPU
  OCL_NDRANGE(1);
}

MAKE_UTEST_FROM_FUNCTION(test_printf_1)

void test_printf_2(void) {
  // Setup kernel and buffers
  OCL_CREATE_KERNEL_FROM_FILE("test_printf", "test_printf_2");
  globals[0] = 4;
  locals[0] = 2;

  // Run the kernel on GPU
  OCL_NDRANGE(1);
}

MAKE_UTEST_FROM_FUNCTION(test_printf_2)

void test_printf_3(void) {
  char c = '@';
  // Setup kernel and buffers
  OCL_CREATE_KERNEL_FROM_FILE("test_printf", "test_printf_3");
  globals[0] = 1;
  locals[0] = 1;
  OCL_SET_ARG(0, sizeof(char), &c);

  // Run the kernel on GPU
  OCL_NDRANGE(1);
}

MAKE_UTEST_FROM_FUNCTION(test_printf_3)

void test_printf_4(void) {
  // Setup kernel and buffers
  OCL_CREATE_KERNEL_FROM_FILE("test_printf", "test_printf_4");
  globals[0] = 1;
  locals[0] = 1;

  // Run the kernel on GPU
  OCL_NDRANGE(1);
}

MAKE_UTEST_FROM_FUNCTION(test_printf_4)

static void test_printf_result(void) {
  cl_int result = 1;
  OCL_CALL(cl_kernel_from_source,
           "kernel void f(global int *o) { *o = printf(\"%d items\\n\", (int)get_global_size(0)); }", "f");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, sizeof(result), &result);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  globals[0] = locals[0] = 1;
  OCL_NDRANGE(1);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, sizeof(result), &result, 0, NULL, NULL);
  OCL_ASSERT(result == 0);
}

MAKE_UTEST_FROM_FUNCTION(test_printf_result)
