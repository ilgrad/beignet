#include "utest.hpp"

/* The global size is not a multiple of the group size: the last, smaller group
   has to continue after the full ones and not start at zero again. Also check
   the group size the driver chooses for a size without useful divisors. */
static void check(uint32_t n, uint32_t group) {
  const cl_uint4 *dst = (const cl_uint4 *)buf_data[0];
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t *v = dst[i].s;
    if (group == 0) group = v[3];
    OCL_ASSERT(v[0] == i);
    OCL_ASSERT(v[1] == i / group);
    OCL_ASSERT(v[2] == i % group);
    OCL_ASSERT(v[3] == (i / group < n / group ? group : n % group));
  }
}

static void compiler_uneven_group(void) {
  const uint32_t n = 1009;
  OCL_CALL(cl_kernel_init, "compiler_uneven_group.cl", "compiler_uneven_group", "-cl-std=CL3.0");
  OCL_CREATE_BUFFER(buf[0], 0, n * sizeof(cl_uint4), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);

  globals[0] = n;
  const size_t sizes[] = {64, 16, 50};
  for (uint32_t i = 0; i < 3; ++i) {
    locals[0] = sizes[i];
    OCL_NDRANGE(1);
    OCL_MAP_BUFFER(0);
    check(n, sizes[i]);
    OCL_UNMAP_BUFFER(0);
  }

  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, globals, NULL, 0, NULL, NULL);
  OCL_FINISH();
  OCL_MAP_BUFFER(0);
  check(n, 0);
  OCL_UNMAP_BUFFER(0);
}

MAKE_UTEST_FROM_FUNCTION(compiler_uneven_group)

/* The GPU begins with group 0 again in each new row: no work item may run twice */
static void compiler_uneven_group_3d(void) {
  const size_t global[] = {13, 11, 7}, local[] = {4, 3, 2}, offset[] = {5, 6, 7}, n = 13 * 11 * 7;
  std::vector<cl_uint> count(n);
  std::vector<cl_uint4> group(n);
  OCL_CALL(cl_kernel_init, "compiler_uneven_group.cl", "compiler_uneven_group_3d", "-cl-std=CL3.0");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, n * sizeof(cl_uint), count.data());
  OCL_CREATE_BUFFER(buf[1], 0, n * sizeof(cl_uint4), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 3, offset, global, local, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, n * sizeof(cl_uint), count.data(), 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[1], CL_TRUE, 0, n * sizeof(cl_uint4), group.data(), 0, NULL, NULL);
  for (size_t i = 0; i < n; ++i) {
    OCL_ASSERT(count[i] == 1);
    OCL_ASSERT(group[i].s[0] == i % 13 / 4);
    OCL_ASSERT(group[i].s[1] == i / 13 % 11 / 3);
    OCL_ASSERT(group[i].s[2] == i / (13 * 11) / 2);
  }
}

MAKE_UTEST_FROM_FUNCTION(compiler_uneven_group_3d)
