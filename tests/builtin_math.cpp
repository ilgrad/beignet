/*
 * The math functions for float, float3 and float16 against the double precision
 * functions of the C library. The limits are those of the OpenCL specification.
 * python/check-math.py tests many more values.
 */
#include "utest.hpp"

#include <cfloat>
#include <cmath>
#include <random>

static const double pi = 3.14159265358979323846;
static double reduce(double x) { return std::remainder(x, 2); } /* for sinpi() and so on */

struct Function {
  const char *name;
  float ulp; /* 0: must be exact */
  double (*reference)(double, double, double);
  const char *expression = nullptr; /* # is the number of elements */
  bool ordinary = false;            /* only for numbers of common size */
};

#define F1(NAME, ULP) {#NAME, ULP, [](double x, double, double) -> double { return std::NAME(x); }, #NAME "(x)"}
#define F2(NAME, ULP) {#NAME, ULP, [](double x, double y, double) -> double { return std::NAME(x, y); }, #NAME "(x, y)"}
#define FN(NAME, ULP, ...)                                   \
  {                                                          \
    #NAME, ULP, [](double x, double y, double z) -> double { \
      (void)y, (void)z;                                      \
      return __VA_ARGS__;                                    \
    }

static const Function functions[] = {F1(acos, 4),  F1(acosh, 4),   F1(asin, 4),  F1(asinh, 4),
                                     F1(atan, 5),  F1(atanh, 5),   F1(cbrt, 2),  F1(ceil, 0),
                                     F1(cos, 4),   F1(cosh, 4),    F1(erf, 16),  F1(erfc, 16),
                                     F1(exp, 3),   F1(exp2, 3),    F1(expm1, 3), F1(fabs, 0),
                                     F1(floor, 0), F1(log, 3),     F1(log10, 3), F1(log1p, 2),
                                     F1(log2, 3),  F1(logb, 0),    F1(rint, 0),  F1(round, 0),
                                     F1(sin, 4),   F1(sinh, 4),    F1(sqrt, 3),  F1(tan, 5),
                                     F1(tanh, 5),  F1(tgamma, 16), F1(trunc, 0), FN(acospi, 5, std::acos(x) / pi),
                                     "acospi(x)"},
                      FN(asinpi, 5, std::asin(x) / pi), "asinpi(x)"
}
, FN(atanpi, 5, std::atan(x) / pi), "atanpi(x)"
}
, FN(cospi, 4, std::fabs(reduce(x)) == .5 ? 0 : std::cos(pi * reduce(x))), "cospi(x)"
}
, FN(sinpi, 4, std::fabs(reduce(x)) == 1 ? std::copysign(0, x) : std::sin(pi * reduce(x))), "sinpi(x)"
}
, FN(tanpi, 6, std::tan(pi *std::remainder(x, 1))), "tanpi(x)", true
}
, FN(exp10, 3, std::pow(10, x)), "exp10(x)"
}
, FN(rsqrt, 2, 1 / std::sqrt(x)), "rsqrt(x)"
}
, FN(degrees, 2, x * 180 / pi), "degrees(x)"
}
, FN(radians, 2, x *pi / 180), "radians(x)"
}
, FN(sign, 0, std::isnan(x) ? 0 : x > 0 ? 1 : x < 0 ? -1 : x), "sign(x)"
}
, FN(half_cos, 8192, std::cos(x)), "half_cos(x)", true
}
, FN(half_exp, 8192, std::exp(x)), "half_exp(x)"
}
, FN(half_exp10, 8192, std::pow(10, x)), "half_exp10(x)"
}
, FN(half_exp2, 8192, std::exp2(x)), "half_exp2(x)"
}
, FN(half_log, 8192, std::log(x)), "half_log(x)"
}
, FN(half_log10, 8192, std::log10(x)), "half_log10(x)"
}
, FN(half_log2, 8192, std::log2(x)), "half_log2(x)"
}
, FN(half_recip, 8192, 1 / x), "half_recip(x)"
}
, FN(half_rsqrt, 8192, 1 / std::sqrt(x)), "half_rsqrt(x)"
}
, FN(half_sin, 8192, std::sin(x)), "half_sin(x)", true
}
, FN(half_sqrt, 8192, std::sqrt(x)), "half_sqrt(x)"
}
, FN(half_tan, 8192, std::tan(x)), "half_tan(x)", true
}
, F2(atan2, 6), F2(copysign, 0), F2(fdim, 0), F2(fmax, 0), F2(fmin, 0), F2(fmod, 0), F2(hypot, 4), F2(pow, 16),
    F2(remainder, 0), FN(atan2pi, 6, std::atan2(x, y) / pi), "atan2pi(x, y)"
}
, FN(divide, 2.5, x / y), "x / y"
}
, FN(half_divide, 8192, x / y), "half_divide(x, y)"
}
, FN(maxmag, 0, std::fabs(x) > std::fabs(y) ? x : std::fabs(y) > std::fabs(x) ? y : std::fmax(x, y)), "maxmag(x, y)"
}
, FN(minmag, 0, std::fabs(x) < std::fabs(y) ? x : std::fabs(y) < std::fabs(x) ? y : std::fmin(x, y)), "minmag(x, y)"
}
, FN(nextafter, 0, std::nextafter(float(x), float(y))), "nextafter(x, y)"
}
, FN(powr, 16, std::pow(std::fabs(x), y)), "powr(fabs(x), y)", true
}
, FN(half_powr, 8192, std::pow(std::fabs(x), y)), "half_powr(fabs(x), y)", true
}
, FN(ldexp, 0, std::ldexp(x, int(y))), "ldexp(x, convert_int#(y))", true
}
, FN(pown, 16, std::pow(x, int(y))), "pown(x, convert_int#(y))", true
}
, FN(rootn, 16, std::pow(std::fabs(x), 1. / (std::abs(int(y)) + 1))),
    "rootn(fabs(x), convert_int#(abs(convert_int#(y))) + 1)", true
}
, FN(fma, 0, std::fma(float(x), float(y), float(z))), "fma(x, y, z)", true
}
, FN(mix, 1e9, x + (y - x) * z), "mix(x, y, z)", true
}
,
}
;

/* Distance in units of the last place, or infinity if a special value is wrong */
static double error(double wanted, float got) {
  if (std::isnan(wanted) || std::isnan(got)) return std::isnan(wanted) && std::isnan(got) ? 0 : INFINITY;
  if (got == float(wanted) || (got == 0 && std::fabs(wanted) < FLT_MIN)) /* the hardware has no denormal numbers */
    return 0;
  if (std::isinf(wanted)) return INFINITY;
  const int exponent = std::fabs(wanted) < FLT_MIN ? -126 : std::min(std::ilogb(wanted), 127);
  return std::fabs((std::isinf(got) ? std::copysign(0x1p128, got) : got) - wanted) / std::ldexp(1, exponent - 23);
}

static std::vector<float> inputs(size_t n, bool ordinary, unsigned seed) {
  static const float special[] = {0,          .5f,      1,       1.5f,    2,        2.5f, 3,        100,
                                  8388607.5f, 16777216, FLT_MIN, FLT_MAX, INFINITY, NAN,  0x1p-20f, .99999994f};
  std::mt19937 random(seed);
  std::vector<float> values(n);
  for (float &x : values) {
    const uint32_t bits = random(), kind = random() % 4;
    if (kind == 0 && !ordinary)
      x = special[bits % 16];
    else if (kind == 1 && !ordinary)
      memcpy(&x, &bits, 4);
    else
      x = std::ldexp(float(bits), int(random() % 12) - 36);
    if (std::fpclassify(x) == FP_SUBNORMAL) x = 0;
    if (random() & 1) x = -x;
  }
  return values;
}

static std::string kernel_source(const Function &f) {
  std::string source;
  for (const std::string n : {"", "3", "16"}) {
    std::string expression = f.expression;
    for (size_t at; (at = expression.find('#')) != std::string::npos;) expression.replace(at, 1, n);
    source += "float" + n + " f" + n + "(float" + n + " x, float" + n + " y, float" + n + " z) { return " + expression +
              "; }\n";
  }
  return source + R"(
    kernel void test(global const float *x, global const float *y, global const float *z, global float *o, global float *o3, global float *o16) {
      size_t i = get_global_id(0), n = get_global_size(0);
      o[i] = f(x[i], y[i], z[i]);
      if (i < n / 3) vstore3(f3(vload3(i, x), vload3(i, y), vload3(i, z)), i, o3);
      if (i < n / 16) vstore16(f16(vload16(i, x), vload16(i, y), vload16(i, z)), i, o16);
    })";
}

static void test(const Function &f) {
  const size_t n = 16 * 3 * 64;
  std::vector<float> in[3], out(n);

  OCL_CALL(cl_kernel_from_source, kernel_source(f), "test");
  for (int i = 0; i < 6; i++) {
    if (i < 3) in[i] = inputs(n, f.ordinary, i + 1);
    OCL_CREATE_BUFFER(buf[i], i < 3 ? CL_MEM_COPY_HOST_PTR : 0, n * sizeof(float), i < 3 ? in[i].data() : nullptr);
    OCL_SET_ARG(i, sizeof(cl_mem), &buf[i]);
  }
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &n, NULL, 0, NULL, NULL);

  for (int width = 0; width < 3; width++) {
    OCL_CALL(clEnqueueReadBuffer, queue, buf[3 + width], CL_TRUE, 0, n * sizeof(float), out.data(), 0, NULL, NULL);
    for (size_t i = 0; i < n; i++) {
      const double wanted = f.reference(in[0][i], in[1][i], in[2][i]), ulp = error(wanted, out[i]);
      if (!(f.ulp == 0 ? ulp == 0 : ulp <= f.ulp)) {
        char text[200];
        snprintf(text, sizeof(text), "x %a y %a z %a: %a instead of %a, error %.1f, vector form %d", in[0][i], in[1][i],
                 in[2][i], out[i], wanted, ulp, width);
        OCL_ASSERTM(false, text);
      }
    }
  }
}

[[maybe_unused]] static const bool added = [] {
  for (const Function &f : functions) UTest(std::string("math_") + f.name, [&f] { test(f); });
  return true;
}();
