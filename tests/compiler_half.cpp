#include "utest.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

typedef _Float16 half;
static const size_t n = 64;

static std::vector<half> numbers(size_t count, float size) {
  std::vector<half> x(count);
  for (half &v : x) v = half((rand() / float(RAND_MAX) - 0.5f) * size);
  return x;
}

static void expect(half value, double exact, size_t item, int result) {
  const half wanted = half(exact);
  if (std::memcmp(&value, &wanted, sizeof(half)))
    printf("item %zu: result %d is %.9g, not %.9g\n", item, result, double(value), double(wanted));
  OCL_ASSERT(!std::memcmp(&value, &wanted, sizeof(half)));
}

static void compiler_half(void) {
  std::vector<half> a = numbers(n, 20), b = numbers(n, 20), out(16 * n);
  a[0] = b[0]; // equal
  a[1] = 65504;
  OCL_CREATE_KERNEL("compiler_half");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, n * sizeof(half), a.data());
  OCL_CREATE_BUFFER(buf[1], CL_MEM_COPY_HOST_PTR, n * sizeof(half), b.data());
  OCL_CREATE_BUFFER(buf[2], 0, out.size() * sizeof(half), NULL);
  for (cl_uint i = 0; i < 3; ++i) OCL_SET_ARG(i, sizeof(cl_mem), &buf[i]);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &n, NULL, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[2], CL_TRUE, 0, out.size() * sizeof(half), out.data(), 0, NULL, NULL);
  for (size_t i = 0; i < n; ++i) {
    const double x = a[i], y = b[i];
    const double expected[16] = {x + y,
                                 x - y,
                                 x * y,
                                 x / y,
                                 double(half(x * y)) + x,
                                 x * y + double(half(0.1)),
                                 -x,
                                 std::fabs(y),
                                 std::sqrt(std::fabs(x)),
                                 x < y ? x : y,
                                 double((x == y) + 2 * (x != y) + 4 * (x > y) + 8 * (x >= y) + 16 * (x <= y)),
                                 i == 1 ? 0 : double(int(half(x * 100))),
                                 double(float(x) * 0.3f),
                                 std::fmod(x, y),
                                 x == 0 ? 1 : std::copysign(x, y),
                                 double(i + 1) * 0x1p-24};
    for (int j = 0; j < 16; ++j)
      if (i != 1 || j != 11) expect(out[16 * i + j], expected[j], i, j); // infinity has no int
  }
}
MAKE_UTEST_FROM_FUNCTION(compiler_half)

static void compiler_half_memory(void) {
  struct {
    cl_char number;
    half value;
  } pair = {7, half(40.25)};
  const half factor = half(1.1), shift[2] = {half(0.3), half(-0.7)};
  const half table[4] = {half(0.1), 5, half(-0.2), 40};
  const size_t local = 16;
  std::vector<half> a = numbers(n, 10), out(4 * n);
  OCL_CREATE_KERNEL_FROM_FILE("compiler_half", "compiler_half_memory");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, n * sizeof(half), a.data());
  OCL_CREATE_BUFFER(buf[1], 0, out.size() * sizeof(half), NULL);
  OCL_SET_ARG(0, sizeof(factor), &factor);
  OCL_SET_ARG(1, sizeof(shift), shift);
  OCL_SET_ARG(2, sizeof(pair), &pair);
  OCL_SET_ARG(3, local * sizeof(half), NULL);
  OCL_SET_ARG(4, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(5, sizeof(cl_mem), &buf[1]);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &n, &local, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[1], CL_TRUE, 0, out.size() * sizeof(half), out.data(), 0, NULL, NULL);
  for (size_t i = 0; i < n; ++i) {
    const size_t group = i / local * local, l = i % local;
    const auto shared = [&](size_t j) { return half(double(a[group + j % local]) * double(factor)); };
    half x = 0;
    for (size_t j = 0; j < 16; ++j) {
      const size_t k = (j * 5 + i) & 15;
      x = half(double(x) + double(half(double(shared(l + k)) + double(table[k & 3]))));
      if (x > pair.value) x = half(double(half(double(x) * 0.5)) + double(shift[0]));
    }
    expect(out[4 * i], double(x), i, 0);
    expect(out[4 * i + 1], double(shared(l / 8 * 8 + 7)) + double(half(double(shared(l / 8 * 8 + 1)) * pair.number)), i,
           1);
    expect(out[4 * i + 2], double(a[group + local - 1 - l]) + double(shift[1]), i, 2);
    expect(out[4 * i + 3], double(shared(l / 8 * 8 + 3)), i, 3);
  }
}
MAKE_UTEST_FROM_FUNCTION(compiler_half_memory)

static void compiler_half_group(void) {
  const size_t local = 32;
  std::vector<half> a(n), out(4 * n);
  for (half &v : a) v = half(rand() % 64 - 32); // the sum is exact
  OCL_CREATE_KERNEL_FROM_FILE("compiler_half", "compiler_half_group");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, n * sizeof(half), a.data());
  OCL_CREATE_BUFFER(buf[1], 0, out.size() * sizeof(half), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &n, &local, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[1], CL_TRUE, 0, out.size() * sizeof(half), out.data(), 0, NULL, NULL);
  for (size_t group = 0; group < n; group += local) {
    double sum = 0, high = -INFINITY, low = INFINITY;
    for (size_t i = group; i < group + local; ++i) sum += double(a[i]);
    for (size_t i = group; i < group + local; ++i) {
      high = std::max(high, double(a[i]));
      expect(out[i], sum, i, 0);
      expect(out[n + i], high, i, 1);
      expect(out[2 * n + i], low, i, 2);
      expect(out[3 * n + i], double(a[group + 3]), i, 3);
      low = std::min(low, double(a[i]));
    }
  }
}
MAKE_UTEST_FROM_FUNCTION(compiler_half_group)

static void compiler_half_image(void) {
  const size_t size[3] = {16, 8, 1}, origin[3] = {};
  const cl_image_format format = {CL_RGBA, CL_HALF_FLOAT};
  std::vector<half> a = numbers(4 * size[0] * size[1], 100), out(a.size());
  cl_image_desc desc = {};
  desc.image_type = CL_MEM_OBJECT_IMAGE2D;
  desc.image_width = size[0];
  desc.image_height = size[1];
  OCL_CREATE_KERNEL_FROM_FILE("compiler_half", "compiler_half_image");
  OCL_CREATE_IMAGE(buf[0], CL_MEM_COPY_HOST_PTR, &format, &desc, a.data());
  OCL_CREATE_IMAGE(buf[1], 0, &format, &desc, NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 2, NULL, size, NULL, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadImage, queue, buf[1], CL_TRUE, origin, size, 0, 0, out.data(), 0, NULL, NULL);
  for (size_t i = 0; i < out.size(); ++i)
    expect(out[i], double(a[i]) + double(half(double(a[i ^ 3]) * 0.5)), i / 4, int(i % 4));
}
MAKE_UTEST_FROM_FUNCTION(compiler_half_image)
