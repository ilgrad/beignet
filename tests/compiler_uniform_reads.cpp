#include "utest.hpp"
#include <array>

namespace {
constexpr size_t items = 16;

void run(void) {
  globals[0] = locals[0] = items;
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, globals, locals, 0, NULL, NULL);
}

void compiler_uniform_reads(void) {
  OCL_CREATE_KERNEL("compiler_uniform_reads");
  constexpr int n = 40;
  std::array<int, n + 1> data;
  int sum = 0;
  for (int i = 0; i <= n; i++) data[i] = i * i - 7;
  for (int i = 0; i < n; i++) sum += data[i] * (i + 1);
  int flag = 3;
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, sizeof(data), data.data());
  OCL_CREATE_BUFFER(buf[1], CL_MEM_COPY_HOST_PTR, sizeof(flag), &flag);
  OCL_CREATE_BUFFER(buf[2], 0, items * sizeof(int), NULL);
  for (int i = 0; i < 3; i++) OCL_SET_ARG(i, sizeof(cl_mem), &buf[i]);
  OCL_SET_ARG(3, sizeof(n), &n);
  run();
  OCL_MAP_BUFFER(2);
  for (size_t i = 0; i < items; i++) OCL_ASSERT(((int *)buf_data[2])[i] == sum + data[n] + flag + 1000 + 50);
  OCL_UNMAP_BUFFER(2);
  /* The next launch sees what this one wrote */
  run();
  OCL_MAP_BUFFER(2);
  for (size_t i = 0; i < items; i++)
    OCL_ASSERT(((int *)buf_data[2])[i] == sum - data[0] + 1000 + data[n] + 50 + 1000 + 50);
  OCL_UNMAP_BUFFER(2);
}

void compiler_uniform_reads_alias(void) {
  OCL_CREATE_KERNEL_FROM_FILE("compiler_uniform_reads", "compiler_uniform_reads_alias");
  std::array<int, 64 + items> data{};
  const int n = 30;
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, sizeof(data), data.data());
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(2, sizeof(n), &n);
  run();
  OCL_MAP_BUFFER(0);
  for (size_t i = 0; i < items; i++) OCL_ASSERT(((int *)buf_data[0])[64 + i] == n * (n - 1) / 2);
  OCL_UNMAP_BUFFER(0);
}

/* The sampler reaches 128 MB of a buffer, and the block messages cannot express every size */
void compiler_large_buffers(void) {
  for (const size_t size : {size_t(200) << 20, size_t(257) << 20}) {
    const cl_uint last = size / sizeof(cl_uint) - 1;
    OCL_CREATE_KERNEL_FROM_FILE("compiler_uniform_reads", "compiler_large_buffers");
    for (int i = 0; i < 3; i++) {
      OCL_CREATE_BUFFER(buf[i], 0, size, NULL);
      const cl_uint pattern = 1 << (4 * i);
      OCL_CALL(clEnqueueFillBuffer, queue, buf[i], &pattern, sizeof(pattern), size - 256, 256, 0, NULL, NULL);
      OCL_SET_ARG(i, sizeof(cl_mem), &buf[i]);
    }
    OCL_CREATE_BUFFER(buf[3], 0, items * sizeof(cl_uint), NULL);
    OCL_SET_ARG(3, sizeof(cl_mem), &buf[3]);
    OCL_SET_ARG(4, sizeof(last), &last);
    run();
    OCL_MAP_BUFFER(3);
    for (size_t i = 0; i < items; i++) OCL_ASSERT(((cl_uint *)buf_data[3])[i] == 0x112);
    OCL_UNMAP_BUFFER(3);
    clReleaseMemObject(buf[1]);
    clReleaseMemObject(buf[2]);
    buf[1] = buf[2] = NULL;

    OCL_CREATE_KERNEL_FROM_FILE("compiler_uniform_reads", "compiler_large_buffers_block");
    const cl_uint at = last + 1 - items;
    OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
    OCL_SET_ARG(1, sizeof(cl_mem), &buf[3]);
    OCL_SET_ARG(2, sizeof(at), &at);
    run();
    std::array<cl_uint, items> written;
    OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, at * sizeof(cl_uint), sizeof(written), written.data(), 0,
             NULL, NULL);
    OCL_MAP_BUFFER(3);
    for (size_t i = 0; i < items; i++) OCL_ASSERT(((cl_uint *)buf_data[3])[i] == 1 && written[i] == i);
    OCL_UNMAP_BUFFER(3);
    clReleaseMemObject(buf[0]);
    clReleaseMemObject(buf[3]);
    buf[0] = buf[3] = NULL;
  }
}
} // namespace

MAKE_UTEST_FROM_FUNCTION(compiler_uniform_reads);
MAKE_UTEST_FROM_FUNCTION(compiler_uniform_reads_alias);
MAKE_UTEST_FROM_FUNCTION(compiler_large_buffers);
