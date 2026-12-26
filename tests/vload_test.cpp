#include "utest.hpp"

template <typename T> static void vload_test(const char *kernelFunc, uint32_t N, uint32_t offset) {
  const size_t n = 8 * 1024;

  // Setup kernel and buffers
  std::string kernelName = kernelFunc + std::to_string((long long unsigned int)N);
  OCL_CALL(cl_kernel_init, "vload_test.cl", kernelName.c_str());
  buf_data[0] = (T *)malloc(sizeof(T) * n);
  for (uint32_t i = 0; i < n; ++i) ((T *)buf_data[0])[i] = i;
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, n * sizeof(T), buf_data[0]);
  OCL_CREATE_BUFFER(buf[1], 0, n * sizeof(uint32_t), NULL);
  free(buf_data[0]);
  buf_data[0] = NULL;

  // Run the kernel
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_SET_ARG(2, sizeof(uint32_t), &offset);
  globals[0] = n / ((N + 1) & ~0x1);
  locals[0] = 256;
  OCL_NDRANGE(1);

  // Check result
  OCL_MAP_BUFFER(0);
  OCL_MAP_BUFFER(1);
  for (uint32_t i = 0; i < globals[0]; ++i) {
    OCL_ASSERT((uint32_t)(((T *)buf_data[0])[i + offset]) == ((uint32_t *)buf_data[1])[i]);
  }
}

#define VLOAD_TEST(T, kT)                                           \
  static void vload_test_##kT(void) {                               \
    uint8_t vectorSize[] = {2, 3, 4, 8, 16};                        \
    for (uint32_t i = 0; i < sizeof(vectorSize); i++) {             \
      for (uint32_t offset = 0; offset < vectorSize[i]; offset++) { \
        vload_test<T>("vload_" #kT, vectorSize[i], offset);         \
      }                                                             \
    }                                                               \
  }                                                                 \
  MAKE_UTEST_FROM_FUNCTION(vload_test_##kT)

VLOAD_TEST(uint8_t, uchar)
VLOAD_TEST(int8_t, char)
VLOAD_TEST(uint16_t, ushort)
VLOAD_TEST(int16_t, short)
VLOAD_TEST(uint32_t, uint)
VLOAD_TEST(int32_t, int)
VLOAD_TEST(float, float)
