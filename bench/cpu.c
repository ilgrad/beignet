// Fair processor version of the math tests: gcc -O3 -march=native -ffast-math -fopenmp cpu.c -lm
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#define BEST(...)                     \
  ({                                  \
    double b = 1e9;                   \
    for (int r = 0; r < 6; r++) {     \
      double s = omp_get_wtime();     \
      __VA_ARGS__;                    \
      double t = omp_get_wtime() - s; \
      if (t < b) b = t;               \
    }                                 \
    b;                                \
  })
#define S(z)    \
  z ^= z << 13; \
  z ^= z >> 17; \
  z ^= z << 5;  \
  z *= 2654435761u;
int main() {
  int n = 1 << 20;
  float *o = aligned_alloc(64, 4L << 24), *x = aligned_alloc(64, 4L << 24), *y = aligned_alloc(64, 4L << 24);
  for (int i = 0; i < 1 << 24; i++) x[i] = rand() * (10.f / RAND_MAX), y[i] = x[i] * .3f;
  typedef float v8 __attribute__((vector_size(32)));
  typedef uint32_t v4 __attribute__((vector_size(16)));
  double t = BEST(_Pragma("omp parallel for") for (int i = 0; i < n / 16; i++) {
    v8 a[8];
    float *f = (float *)a;
    for (int j = 0; j < 64; j++) f[j] = 1 + j % 4 + (i * 16 + j / 4) * 1e-6f;
    for (int k = 0; k < 128; k++) {
      a[0] = a[0] * .999f + .001f;
      a[1] = a[1] * .999f + .001f;
      a[2] = a[2] * .999f + .001f;
      a[3] = a[3] * .999f + .001f;
      a[4] = a[4] * .999f + .001f;
      a[5] = a[5] * .999f + .001f;
      a[6] = a[6] * .999f + .001f;
      a[7] = a[7] * .999f + .001f;
    }
    for (int j = 0; j < 16; j++) o[i * 16 + j] = f[4 * j] + f[4 * j + 1] + f[4 * j + 2] + f[4 * j + 3];
  });
  printf("float math        %8.1f GFLOPS\n", n * 128. * 8 / t / 1e9);
  t = BEST(_Pragma("omp parallel for simd") for (int i = 0; i < 1 << 24; i++) y[i] += .5f * x[i]);
  printf("a*x+y             %8.1f GB/s\n", 12. * (1 << 24) / t / 1e9);
  t = BEST(_Pragma("omp parallel for simd") for (int i = 0; i < 1 << 22; i++) o[i] =
               sinf(x[i]) * cosf(x[i]) + expf(-x[i]) + sqrtf(x[i]) + logf(x[i] + 1));
  printf("sin cos exp log   %8.1f M values/s\n", (1 << 22) / t / 1e6);
  int m = 8192;
  float *X = x, *Y = x + m, *Z = x + 2 * m, *W = x + 3 * m;
  t = BEST(_Pragma("omp parallel for") for (int i = 0; i < m; i++) {
    float a = 0, b = 0, c = 0;
    _Pragma("omp simd reduction(+:a,b,c)") for (int j = 0; j < m; j++) {
      float dx = X[j] - X[i], dy = Y[j] - Y[i], dz = Z[j] - Z[i], r = 1 / sqrtf(dx * dx + dy * dy + dz * dz + .01f),
            s = W[j] * r * r * r;
      a += dx * s;
      b += dy * s;
      c += dz * s;
    }
    o[i] = a + b + c;
  });
  printf("n-body            %8.1f M pairs/s\n", (double)m * m / t / 1e6);
  int w = 1024;
  long sum;
  int *I = (int *)o;
  t = BEST(sum = 0;
           _Pragma("omp parallel for schedule(dynamic,4) reduction(+:sum)") for (int v = 0; v < w;
                                                                                 v++) for (int u = 0; u < w; u += 8) {
             float cx[8], cy = v * 3.f / w - 1.5f, a[8] = {0}, b[8] = {0};
             int c[8] = {0};
             for (int j = 0; j < 8; j++) cx[j] = (u + j) * 3.f / w - 2;
             for (int i = 0; i < 256; i++) {
               int live = 0;
               for (int j = 0; j < 8; j++) {
                 float aa = a[j] * a[j], bb = b[j] * b[j];
                 int l = aa + bb < 4;
                 float nb = 2 * a[j] * b[j] + cy, na = aa - bb + cx[j];
                 a[j] = l ? na : a[j];
                 b[j] = l ? nb : b[j];
                 c[j] += l;
                 live += l;
               }
               if (!live) break;
             }
             for (int j = 0; j < 8; j++) {
               I[v * w + u + j] = c[j];
               sum += c[j];
             }
           });
  printf("Mandelbrot        %8.1f ms (sum %ld)\n", t * 1e3, sum);
  uint32_t *q = (uint32_t *)o;
  t = BEST(_Pragma("omp parallel for") for (int i = 0; i < n / 16; i++) {
    v4 a[4];
    for (int j = 0; j < 16; j++) ((uint32_t *)a)[j] = i * 16 + j;
    for (int k = 0; k < 256; k++) {
      S(a[0]) S(a[1]) S(a[2]) S(a[3])
    }
    for (int j = 0; j < 16; j++) q[i * 16 + j] = ((uint32_t *)a)[j];
  });
  printf("integer math      %8.1f G ops/s\n", n * 256. * 7 / t / 1e9);
}
