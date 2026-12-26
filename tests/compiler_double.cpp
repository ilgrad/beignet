#include "utest.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

static const size_t n = 64;

static std::vector<double> numbers(size_t count, double size) {
  std::vector<double> x(count);
  for (double &v : x) v = (rand() / double(RAND_MAX) - 0.5) * size;
  return x;
}

static bool same(double x, double y) { return std::memcmp(&x, &y, sizeof(x)) == 0; }

static void compiler_double(void) {
  std::vector<double> a = numbers(n, 100), b = numbers(n, 100), out(24 * n);
  a[0] = b[0]; // equal
  a[1] = 1e300;
  OCL_CREATE_KERNEL("compiler_double");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, n * sizeof(double), a.data());
  OCL_CREATE_BUFFER(buf[1], CL_MEM_COPY_HOST_PTR, n * sizeof(double), b.data());
  OCL_CREATE_BUFFER(buf[2], 0, out.size() * sizeof(double), NULL);
  for (cl_uint i = 0; i < 3; ++i) OCL_SET_ARG(i, sizeof(cl_mem), &buf[i]);
  for (const size_t local : {8, 64}) {
    OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &n, &local, 0, NULL, NULL);
    OCL_CALL(clEnqueueReadBuffer, queue, buf[2], CL_TRUE, 0, out.size() * sizeof(double), out.data(), 0, NULL, NULL);
    for (size_t i = 0; i < n; ++i) {
      const double x = a[i], y = b[i];
      uint64_t bits;
      std::memcpy(&bits, &x, sizeof(bits));
      const double expected[24] = {x + y,
                                   x - y,
                                   x * y,
                                   x / y,
                                   -x,
                                   std::fabs(x),
                                   std::sqrt(std::fabs(x)),
                                   std::fma(x, y, 0.1),
                                   x < y ? x : y,
                                   double((x == y) + 2 * (x != y) + 4 * (x > y) + 8 * (x >= y) + 16 * (x <= y)),
                                   std::floor(x),
                                   std::rint(y),
                                   std::fmod(x, y),
                                   double(int(y)),
                                   int(i) / 3.0,
                                   double(float(x)),
                                   double(int64_t(y * 1e6)),
                                   double(bits >> 1),
                                   double(short(y)),
                                   double(uint8_t(int(std::fabs(y)))),
                                   std::ldexp(x, int(i) - 32),
                                   std::max(x, y),
                                   0.1,
                                   5e-324 * double(i + 1)};
      for (int j = 0; j < 24; ++j) {
        if (!same(out[24 * i + j], expected[j]))
          printf("result %d for %.17g and %.17g is %.17g, not %.17g\n", j, x, y, out[24 * i + j], expected[j]);
        OCL_ASSERT(same(out[24 * i + j], expected[j]));
      }
    }
  }
}
MAKE_UTEST_FROM_FUNCTION(compiler_double)

static void compiler_double_memory(void) {
  struct {
    cl_int number;
    double value;
  } pair = {7, 40.25};
  const double factor = 1.1, shift[2] = {0.3, -0.7}, table[4] = {0.1, 5, -0.2, 40};
  const size_t local = 16;
  std::vector<double> a = numbers(n, 10), out(4 * n);
  OCL_CREATE_KERNEL_FROM_FILE("compiler_double", "compiler_double_memory");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, sizeof(table), (void *)table);
  OCL_CREATE_BUFFER(buf[1], CL_MEM_COPY_HOST_PTR, n * sizeof(double), a.data());
  OCL_CREATE_BUFFER(buf[2], 0, out.size() * sizeof(double), NULL);
  OCL_SET_ARG(0, sizeof(factor), &factor);
  OCL_SET_ARG(1, sizeof(shift), shift);
  OCL_SET_ARG(2, sizeof(pair), &pair);
  OCL_SET_ARG(3, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(4, local * sizeof(double), NULL);
  OCL_SET_ARG(5, sizeof(cl_mem), &buf[1]);
  OCL_SET_ARG(6, sizeof(cl_mem), &buf[2]);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &n, &local, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[2], CL_TRUE, 0, out.size() * sizeof(double), out.data(), 0, NULL, NULL);
  const auto shared = [&](size_t i) {
    double sum = 0;
    for (size_t j = 0; j <= (i & 15); ++j) sum += double(j) * factor;
    return sum + shift[0];
  };
  for (size_t i = 0; i < n; ++i) {
    double x = a[i], first = 0;
    for (int j = 0; j < 16; ++j) {
      x = x > 1 ? x * 0.5 : x * factor + table[j & 3];
      if (j == 0) first = x;
      if (x > pair.value) break;
      x += shift[1];
    }
    const double expected[4] = {2.0 * pair.number, 2 * shared(i / local * local + (i + 1) % local), 2 * first, 2 * x};
    // x * factor + ... may be rounded once or twice
    for (int j = 0; j < 4; ++j) OCL_ASSERT(std::fabs(out[4 * i + j] - expected[j]) < 1e-13);
  }
}
MAKE_UTEST_FROM_FUNCTION(compiler_double_memory)

static void compiler_double_spill(void) {
  std::vector<double> a = numbers(n + 16, 2), out(16 * n);
  OCL_CREATE_KERNEL_FROM_FILE("compiler_double", "compiler_double_spill");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, a.size() * sizeof(double), a.data());
  OCL_CREATE_BUFFER(buf[1], 0, out.size() * sizeof(double), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &n, NULL, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[1], CL_TRUE, 0, out.size() * sizeof(double), out.data(), 0, NULL, NULL);
  for (size_t i = 0; i < n; ++i) {
    double v[16], w[16], x[16], y[16], z[16], old[16];
    for (int k = 0; k < 16; ++k) {
      v[k] = a[i + k];
      w[k] = v[k] * 1.5;
      x[k] = v[k] - w[k];
      y[k] = v[k] * w[k];
      z[k] = w[k] + 0.25;
    }
    for (int j = 0; j < 3; ++j) {
      std::copy(w, w + 16, old);
      for (int k = 0; k < 16; ++k) {
        v[k] = std::fma(v[k], old[(k + 1) & 15], x[k]);
        if ((i + j) & 1) w[k] = y[k] - z[15 - k];
        x[k] = x[k] * 0.75 + v[k];
      }
      for (int k = 0; k < 16; ++k) {
        y[k] = w[k] - x[k] * 0.5;
        z[k] = z[k] + y[k] * 0.125;
      }
    }
    for (int k = 0; k < 16; ++k) OCL_ASSERT(std::fabs(out[16 * i + k] - (v[k] + w[k] + x[k] + y[k] + z[k])) < 1e-12);
  }
}
MAKE_UTEST_FROM_FUNCTION(compiler_double_spill)
