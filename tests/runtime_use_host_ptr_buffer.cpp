#include "utest.hpp"
#include <sys/mman.h>

static void runtime_use_host_ptr_buffer(void) {
  const size_t n = 4096 * 100;

  // Setup kernel and buffers
  OCL_CREATE_KERNEL("runtime_use_host_ptr_buffer");

  int ret = posix_memalign(&buf_data[0], 64, sizeof(uint32_t) * n);
  OCL_ASSERT(ret == 0);

  for (uint32_t i = 0; i < n; ++i) ((uint32_t *)buf_data[0])[i] = i;
  OCL_CREATE_BUFFER(buf[0], CL_MEM_USE_HOST_PTR, n * sizeof(uint32_t), buf_data[0]);

  // Run the kernel
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  globals[0] = n;
  locals[0] = 256;
  OCL_NDRANGE(1);

  // Check result
  void *mapptr =
      (int *)clEnqueueMapBuffer(queue, buf[0], CL_TRUE, CL_MAP_READ, 0, n * sizeof(uint32_t), 0, NULL, NULL, NULL);
  OCL_ASSERT(mapptr == buf_data[0]);
  for (uint32_t i = 0; i < n; ++i) OCL_ASSERT(((uint32_t *)buf_data[0])[i] == i / 2);
  clEnqueueUnmapMemObject(queue, buf[0], mapptr, 0, NULL, NULL);

  free(buf_data[0]);
  buf_data[0] = NULL;
}

MAKE_UTEST_FROM_FUNCTION(runtime_use_host_ptr_buffer)

// Constant data of a program, which the GPU cannot use in place
static void runtime_use_host_ptr_read_only(void) {
  const size_t n = 4096, size = n * sizeof(uint32_t);
  const uint32_t one = 0x3f800000; // the kernel copies floats

  OCL_CREATE_KERNEL("test_copy_buffer");
  auto *data = static_cast<uint32_t *>(mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  OCL_ASSERT(data != MAP_FAILED);
  for (uint32_t i = 0; i < n; ++i) data[i] = one + i;
  OCL_ASSERT(mprotect(data, size, PROT_READ) == 0);
  OCL_CREATE_BUFFER(buf[0], CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY, size, data);
  OCL_CREATE_BUFFER(buf[1], 0, size, NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);

  OCL_MAP_BUFFER(1);
  for (uint32_t i = 0; i < n; ++i) OCL_ASSERT(((uint32_t *)buf_data[1])[i] == one + i);
  OCL_UNMAP_BUFFER(1);

  cl_int err;
  void *map = clEnqueueMapBuffer(queue, buf[0], CL_TRUE, CL_MAP_READ, 0, size, 0, NULL, NULL, &err);
  OCL_ASSERT(err == CL_SUCCESS && map == data && data[n - 1] == one + n - 1);
  OCL_ASSERT(clEnqueueUnmapMemObject(queue, buf[0], map, 0, NULL, NULL) == CL_SUCCESS);
  OCL_ASSERT(clFinish(queue) == CL_SUCCESS);
  clReleaseMemObject(buf[0]);
  buf[0] = NULL;
  munmap(data, size);
}

MAKE_UTEST_FROM_FUNCTION(runtime_use_host_ptr_read_only)
