#include "utest.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

static double wrap(double turns) { return turns - 2 * std::rint(turns / 2); } // sin(pi x) without loss

static std::vector<double> expected(double x) {
  const double s = x / 32, a = std::fabs(x), pi = M_PI, t = (x + 32) / 64;
  return {std::exp(x),
          std::exp2(x),
          std::pow(10.0, x),
          std::expm1(x),
          std::sinh(x),
          std::cosh(x),
          std::tanh(x),
          std::log(a),
          std::log2(a),
          std::log10(a),
          std::log1p(a),
          std::asinh(x),
          std::acosh(1 + a),
          std::atanh(s),
          std::cbrt(x),
          1 / std::sqrt(a),
          std::sin(x),
          std::cos(x),
          std::tan(x),
          std::sin(x * 1e20),
          std::atan(x),
          std::atan2(x, s + 1),
          std::asin(s),
          std::acos(s),
          std::erf(x),
          std::erfc(x),
          std::tgamma(a + 0.5),
          std::lgamma(a + 3),
          std::pow(a, x),
          x * x * x * x * x,
          std::pow(a, 0.2),
          std::hypot(x, 3),
          std::fmod(x * 1e9, 3),
          std::remainder(x, 0.7),
          std::sin(pi * wrap(x)),
          std::cos(pi * wrap(x)),
          std::sqrt(x * x + 14),
          x + (2 - x) * 0.25,
          t * t * (3 - 2 * t),
          std::nextafter(x, 100)};
}

/* tests/python/check-double.py looks at the last digits, this is a quick test of everything */
static void builtin_double(void) {
  const size_t n = 256;
  std::vector<double> x(n), out(40 * n);
  for (size_t i = 0; i < n; ++i) x[i] = (double(i) - 127.6) / 5;
  OCL_CREATE_KERNEL("builtin_double");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, n * sizeof(double), x.data());
  OCL_CREATE_BUFFER(buf[1], 0, out.size() * sizeof(double), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &n, NULL, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[1], CL_TRUE, 0, out.size() * sizeof(double), out.data(), 0, NULL, NULL);
  for (size_t i = 0; i < n; ++i) {
    const std::vector<double> right = expected(x[i]);
    for (size_t j = 0; j < right.size(); ++j) {
      const double got = out[40 * i + j], error = std::fabs(got - right[j]);
      const bool ok = error <= 1e-14 * std::max(std::fabs(right[j]), j == 34 || j == 35 ? 1.0 : 0.0);
      if (!ok) printf("function %zu of %.17g is %.17g, not %.17g\n", j, x[i], got, right[j]);
      OCL_ASSERT(ok);
    }
  }
}
MAKE_UTEST_FROM_FUNCTION(builtin_double)
