#include "utest.hpp"
#include <algorithm>
#include <vector>

/* The compiler chooses the dimension in which neighbours share a thread. Every item must run once, with its own ids */
static void check(const char *name, cl_uint dims, const size_t (&global)[3], const size_t *local) {
  const uint32_t row = global[dims - 1], rows = global[dims - 2], all = global[0] * global[1] * global[2];
  std::vector<uint32_t> a(all), runs(all), out(all * 4);
  for (uint32_t i = 0; i < all; i++) a[i] = i * 2654435761u;
  OCL_CALL(cl_kernel_init, "compiler_lane_order.cl", name, "-cl-std=CL3.0");
  OCL_CREATE_BUFFER(buf[0], 0, all * 16, NULL);
  OCL_CREATE_BUFFER(buf[1], CL_MEM_COPY_HOST_PTR, all * 4, runs.data());
  OCL_CREATE_BUFFER(buf[2], CL_MEM_COPY_HOST_PTR, all * 4, a.data());
  for (cl_uint i = 0; i < 3; i++) OCL_SET_ARG(i, sizeof(cl_mem), &buf[i]);
  OCL_SET_ARG(3, sizeof(row), &row);
  OCL_SET_ARG(4, sizeof(rows), &rows);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, dims, NULL, global, local, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, all * 16, out.data(), 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[1], CL_TRUE, 0, all * 4, runs.data(), 0, NULL, NULL);

  const size_t size[3] = {out[3] & 1023, out[3] >> 10 & 1023, out[3] >> 20};
  for (cl_uint d = 0; local && d < dims; d++) OCL_ASSERT(size[d] == local[d]);
  if (!local) OCL_ASSERT(size[dims - 1] >= 16); // not the group of rows with one number each
  for (uint32_t i = 0; i < all; i++) {
    const size_t at[3] = {dims == 2 ? i / row : i / row / rows, dims == 2 ? i % row : i / row % rows,
                          dims == 2 ? 0 : i % row};
    size_t other[3]; // the item with the opposite place in the group
    uint32_t ids = 0, sum = 0;
    for (int d = 0; d < 3; d++) {
      const size_t first = at[d] / size[d] * size[d], last = std::min(first + size[d], global[d]) - 1;
      ids |= (at[d] - first) << 8 * d;
      other[d] = first + last - at[d];
    }
    for (uint32_t k = 0; k < row; k++) sum += a[i / row * row + k];
    OCL_ASSERT(runs[i] == 1);
    OCL_ASSERT(out[i * 4] == sum);
    OCL_ASSERT(out[i * 4 + 2] == ids);
    OCL_ASSERT(out[i * 4 + 1] ==
               (dims == 2 ? other[0] * row + other[1] : (other[0] * rows + other[1]) * row + other[2]));
  }
  for (cl_uint i = 0; i < 3; i++) {
    OCL_CALL(clReleaseMemObject, buf[i]);
    buf[i] = NULL;
  }
}

static void compiler_lane_order(void) {
  const size_t even[3] = {48, 64, 1}, uneven[3] = {37, 53, 1}, cube[3] = {6, 10, 32}, uneven_cube[3] = {5, 7, 19};
  const size_t squares[][3] = {{16, 16, 1}, {16, 1, 1}, {1, 16, 1}, {3, 4, 1}, {8, 32, 1}};
  const size_t cubes[][3] = {{2, 5, 8}, {6, 1, 4}, {1, 1, 16}, {3, 2, 32}};
  check("rows", 2, even, NULL);
  check("cube", 3, cube, NULL);
  for (const auto &local : squares) {
    check("rows", 2, even, local);
    check("rows", 2, uneven, local);
  }
  for (const auto &local : cubes) {
    check("cube", 3, cube, local);
    check("cube", 3, uneven_cube, local);
  }
}

MAKE_UTEST_FROM_FUNCTION(compiler_lane_order)
