/* Vectors at addresses that are no multiple of their alignment, and partly filled vectors. */
#include "utest_helper.hpp"
#include <vector>

static void copy_at_any_address(const char *name, size_t size)
{
  const size_t n = 32, bytes = n * size + 8;
  OCL_CREATE_KERNEL_FROM_FILE("compiler_packed_vector", name);
  OCL_CREATE_BUFFER(buf[0], 0, bytes, NULL);
  OCL_CREATE_BUFFER(buf[1], 0, bytes, NULL);
  for (cl_uint offset = 0; offset < 8; offset++) {
    OCL_MAP_BUFFER(0);
    OCL_MAP_BUFFER(1);
    for (size_t i = 0; i < bytes; i++) {
      ((uint8_t *)buf_data[0])[i] = i * 7 + (i >> 8) + 1;
      ((uint8_t *)buf_data[1])[i] = 0xaa;
    }
    OCL_UNMAP_BUFFER(0);
    OCL_UNMAP_BUFFER(1);
    OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
    OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
    OCL_SET_ARG(2, sizeof(offset), &offset);
    globals[0] = n;
    OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, globals, NULL, 0, NULL, NULL);
    OCL_MAP_BUFFER(0);
    OCL_MAP_BUFFER(1);
    for (size_t i = 0; i < bytes; i++) {
      const bool inside = i >= offset && i < offset + n * size;
      OCL_ASSERT(((uint8_t *)buf_data[1])[i] == (inside ? ((uint8_t *)buf_data[0])[i] : 0xaa));
    }
    OCL_UNMAP_BUFFER(0);
    OCL_UNMAP_BUFFER(1);
  }
}

#define PACKED_TEST(T, SIZE)                                       \
static void compiler_packed_vector_##T(void)                       \
{                                                                  \
  copy_at_any_address("copy_" #T, SIZE);                           \
}                                                                  \
MAKE_UTEST_FROM_FUNCTION(compiler_packed_vector_##T);

PACKED_TEST(uchar16, 16)
PACKED_TEST(ushort8, 16)
PACKED_TEST(int8, 32)
PACKED_TEST(int16, 64)
PACKED_TEST(long16, 128)

static void compiler_partly_filled_vector(void)
{
  const size_t n = 16;
  OCL_CREATE_KERNEL_FROM_FILE("compiler_packed_vector", "upper_half");
  OCL_CREATE_BUFFER(buf[0], 0, n * sizeof(cl_int4), NULL);
  OCL_CREATE_BUFFER(buf[1], 0, n * sizeof(cl_int8), NULL);
  OCL_MAP_BUFFER(0);
  for (size_t i = 0; i < 4 * n; i++)
    ((cl_int *)buf_data[0])[i] = i + 1;
  OCL_UNMAP_BUFFER(0);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  globals[0] = n;
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, globals, NULL, 0, NULL, NULL);
  OCL_MAP_BUFFER(1);
  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j < 4; j++)
      OCL_ASSERT(((cl_int *)buf_data[1])[8 * i + 4 + j] == (cl_int)(4 * i + j + 1));
  OCL_UNMAP_BUFFER(1);
}
MAKE_UTEST_FROM_FUNCTION(compiler_partly_filled_vector);
