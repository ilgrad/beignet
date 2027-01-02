# Programs

[Back to the README](../README.md)

Real programs on a ThinkPad X230 (HD Graphics 4000, Fedora 45), on 2027-01-02, with version 2.1.2.
Every result is compared with the one of the processor. Where the program itself has another algorithm there, or none,
the same OpenCL program runs on [PoCL](https://portablecl.org), an independent OpenCL for processors.

| Program | Tested | Result |
|---|---|---|
| [darktable](https://www.darktable.org) 5.8.0, photos | its own 193 test pictures | all run on the graphics unit, nearly all differ only by rounding, see below |
| [GEGL](https://gegl.org) 0.4.72, the engine of GIMP | 35 operations | all equal |
| [OpenCV](https://opencv.org) 5.1.0, computer vision | 78 functions, 90 OpenCL programs | all equal |
| [ffmpeg](https://ffmpeg.org) 9.0, video | 26 filters | all equal to PoCL, the 16 that the processor has too are equal to it |
| [ImageMagick](https://imagemagick.org) 7.1.2, pictures | 15 operations | all equal to PoCL, 9 equal to the processor, see below |
| [VkFFT](https://github.com/DTolm/VkFFT) 1.3.4, Fourier transforms | 50 sizes with `float` and with `double` | all 100 as exact as they should be |
| [LightGBM](https://lightgbm.readthedocs.io) 4.7.0, machine learning | 12 models | all as good as those of the processor |
| [PyOpenCL](https://github.com/inducer/pyopencl) 2026.1.5, sorting, sums, arrays | its own tests | all but one passed, this one has an error itself |
| [silx](https://www.silx.org) 3.1.3, tomography and pictures of X-rays | 59 results | all equal |
| [OpenMM](https://openmm.org) 8.6.1, molecules | forces and energy of 46 systems | all as exact as they should be |
| [clBLAS](https://github.com/clMathLibraries/clBLAS) 2.12, matrices | 100 results | all equal |
| [CLBlast](https://github.com/CNugteren/CLBlast) 1.7.0, matrices | its own tests of 186 functions against OpenBLAS | 124,457 comparisons right, 265 wrong by errors of CLBlast, see below |

"Equal" allows what rounding causes: one or two steps of 255 for pictures, at most 0.0001 of the largest number for
functions with `float`. Each script has the limits.

## Speed

The same work on the graphics unit and on the processor, which uses all its threads and its vector instructions (AVX).
Right of the middle the graphics unit is faster. Each number is the middle or the mean of several runs without the
compilation of the kernels. A warm laptop is up to 10% slower, so smaller differences are gray: equal.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/programs-dark.svg">
  <img alt="Real programs: graphics unit against processor" src="images/programs-light.svg" width="820">
</picture>

### darktable

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-darktable-dark.svg">
  <img alt="darktable: graphics unit against processor" src="images/speed-darktable-light.svg" width="820">
</picture>

<details><summary>All numbers</summary>

<!-- darktable -->

| Picture | processor, s | graphics unit, s | times faster |
|---|---|---|---|
| surfblur-small-radius | 6.7 | 2.1 | 3.3 |
| colorbalancergb | 5.3 | 1.8 | 2.9 |
| agx-sdr-legacy | 6.9 | 3.0 | 2.3 |
| agx | 3.5 | 1.5 | 2.3 |
| coloreq-guided-filter | 7.0 | 3.5 | 2 |
| contrast-texture | 17.1 | 8.8 | 1.9 |
| colorbalancergb-ucs | 10.5 | 5.4 | 1.9 |
| denoise-bilateral | 15.2 | 8.6 | 1.8 |
| color-harmonizer | 9.4 | 5.3 | 1.8 |
| sigmoid | 9.2 | 5.7 | 1.6 |
| lensfun | 8.0 | 5.0 | 1.6 |
| capture-sharpen | 8.8 | 5.7 | 1.5 |
| filmic-rgb | 1.5 | 1.0 | 1.5 |
| denoiseprofile-wavelets | 6.4 | 4.5 | 1.4 |
| demosaic-xtrans-vng | 4.2 | 3.2 | 1.3 |
| diffuse | 10.2 | 9.1 | 1.1 |
| exposure | 0.8 | 0.8 | 1 |
| blurs | 7.5 | 7.6 | 0.98 |
| demosaic-fdc | 12.2 | 12.4 | 0.98 |
| defringe | 8.7 | 9.0 | 0.97 |
| denoiseprofile-nlmeans | 17.4 | 19.7 | 0.88 |
| multiple-modules | 19.6 | 22.6 | 0.87 |
| denoise-nlmeans | 11.1 | 13.8 | 0.8 |
| local-contrast | 1.8 | 2.6 | 0.7 |
| hl-reconstruct-filmicrgb | 34.8 | 57.0 | 0.61 |
| retouch-heal | 18.4 | 36.1 | 0.51 |

<!-- /darktable -->

</details>

### GEGL (GIMP)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-gegl-dark.svg">
  <img alt="GEGL (GIMP): graphics unit against processor" src="images/speed-gegl-light.svg" width="820">
</picture>

<details><summary>All numbers</summary>

<!-- gegl -->

| Operation | processor, ms | graphics unit, ms | times faster |
|---|---|---|---|
| bilateral-filter | 18203 | 1238 | 15 |
| motion-blur-linear | 2773 | 660 | 4.2 |
| alien-map | 396 | 270 | 1.5 |
| edge-laplace | 939 | 648 | 1.4 |
| snn-mean | 3179 | 2506 | 1.3 |
| vignette | 442 | 404 | 1.1 |
| noise-hsv | 5949 | 5598 | 1.1 |
| color-to-alpha | 476 | 466 | 1 |
| box-blur | 574 | 573 | 1 |
| pixelize | 372 | 415 | 0.9 |
| stretch-contrast | 352 | 407 | 0.86 |
| noise-hurl | 451 | 533 | 0.85 |
| exposure | 358 | 476 | 0.75 |
| levels | 380 | 512 | 0.74 |
| hue-chroma | 941 | 1268 | 0.74 |
| color-exchange | 167 | 228 | 0.73 |
| brightness-contrast | 386 | 528 | 0.73 |
| posterize | 1055 | 1464 | 0.72 |
| shadows-highlights | 919 | 1276 | 0.72 |
| invert-linear | 233 | 346 | 0.67 |
| mono-mixer | 167 | 255 | 0.65 |
| color-temperature | 230 | 352 | 0.65 |
| video-degradation | 170 | 269 | 0.63 |
| value-invert | 159 | 267 | 0.6 |
| opacity | 144 | 266 | 0.54 |
| texturize-canvas | 164 | 313 | 0.52 |
| red-eye-removal | 142 | 273 | 0.52 |
| threshold | 98 | 211 | 0.46 |
| oilify | 8419 | 26907 | 0.31 |

<!-- /gegl -->

</details>

### ImageMagick

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-imagemagick-dark.svg">
  <img alt="ImageMagick: graphics unit against processor" src="images/speed-imagemagick-light.svg" width="820">
</picture>

<details><summary>All numbers</summary>

<!-- imagemagick -->

| Operation | processor, ms | graphics unit, ms | times faster |
|---|---|---|---|
| motion-blur | 151499 | 356 | 426 |
| rotational-blur | 27395 | 359 | 76 |
| blur | 5899 | 378 | 16 |
| unsharp-wide | 8376 | 598 | 14 |
| unsharp | 4451 | 498 | 8.9 |
| modulate | 349 | 85 | 4.1 |
| contrast | 318 | 90 | 3.5 |
| resize-double | 4119 | 1262 | 3.3 |
| equalize | 735 | 242 | 3 |
| local-contrast | 2649 | 948 | 2.8 |
| despeckle | 2776 | 1245 | 2.2 |
| function | 214 | 116 | 1.8 |
| resize-half | 446 | 334 | 1.3 |
| wavelet-denoise | 2234 | 1931 | 1.2 |
| grayscale | 168 | 167 | 1 |

<!-- /imagemagick -->

</details>

### ffmpeg

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-ffmpeg-dark.svg">
  <img alt="ffmpeg: graphics unit against processor" src="images/speed-ffmpeg-light.svg" width="820">
</picture>

<details><summary>All numbers</summary>

<!-- ffmpeg -->

| Filter | processor, pictures/s | graphics unit, pictures/s | times faster |
|---|---|---|---|
| dilation threshold | 62 | 96 | 1.5 |
| roberts | 183 | 266 | 1.5 |
| dilation | 55 | 77 | 1.4 |
| erosion | 55 | 77 | 1.4 |
| boxblur | 60 | 60 | 1 |
| prewitt | 139 | 133 | 0.96 |
| sobel | 148 | 133 | 0.9 |
| boxblur twice | 54 | 40 | 0.74 |
| transpose flip | 476 | 218 | 0.46 |
| avgblur | 160 | 73 | 0.46 |
| transpose | 478 | 218 | 0.46 |
| convolution blur | 235 | 86 | 0.37 |
| convolution edges | 235 | 86 | 0.37 |
| avgblur wide | 160 | 41 | 0.26 |
| copy | 2396 | 479 | 0.2 |

<!-- /ffmpeg -->

</details>

### OpenCV

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-opencv-dark.svg">
  <img alt="OpenCV: graphics unit against processor" src="images/speed-opencv-light.svg" width="820">
</picture>

<details><summary>All numbers</summary>

<!-- opencv -->

| Function | processor, ms | graphics unit, ms | times faster |
|---|---|---|---|
| pow | 3.95 | 1.33 | 3 |
| resize area | 4.87 | 2.06 | 2.4 |
| bilateralFilter | 34.35 | 16.67 | 2.1 |
| phase | 2.19 | 1.58 | 1.4 |
| log | 1.49 | 1.17 | 1.3 |
| warpAffine | 4.77 | 3.87 | 1.2 |
| exp | 1.45 | 1.20 | 1.2 |
| warpPerspective | 4.71 | 3.90 | 1.2 |
| cvtColor BGR2HLS | 2.96 | 2.53 | 1.2 |
| magnitude | 1.83 | 1.59 | 1.2 |
| CLAHE | 4.67 | 4.17 | 1.1 |
| cornerHarris | 14.80 | 13.48 | 1.1 |
| divide float | 1.72 | 1.66 | 1 |
| multiply float | 1.72 | 1.71 | 1 |
| cvtColor BGR2Lab | 3.76 | 3.78 | 0.99 |
| sqrt | 1.21 | 1.23 | 0.98 |
| undistort | 23.57 | 24.04 | 0.98 |
| cvtColor BGR2Luv | 4.70 | 4.83 | 0.97 |
| fastNlMeans | 83.42 | 86.59 | 0.96 |
| adaptiveThreshold | 1.43 | 1.49 | 0.96 |
| resize cubic float | 1.96 | 2.06 | 0.95 |
| threshold Otsu | 1.07 | 1.17 | 0.91 |
| meanStdDev | 0.62 | 0.69 | 0.9 |
| pyrDown | 1.44 | 1.69 | 0.85 |
| copyMakeBorder | 0.56 | 0.67 | 0.84 |
| transpose | 2.31 | 2.92 | 0.79 |
| gemm | 0.76 | 0.98 | 0.78 |
| split | 1.34 | 1.89 | 0.71 |
| reduce | 0.15 | 0.22 | 0.68 |
| convertScaleAbs | 0.50 | 0.74 | 0.68 |
| Canny | 4.44 | 6.63 | 0.67 |
| Laplacian | 0.69 | 1.05 | 0.66 |
| normalize | 0.82 | 1.25 | 0.66 |
| GaussianBlur float | 3.03 | 4.94 | 0.61 |
| remap | 5.36 | 8.81 | 0.61 |
| resize linear | 1.04 | 1.72 | 0.6 |
| sepFilter2D | 1.94 | 3.32 | 0.58 |
| medianBlur 5 | 3.28 | 5.83 | 0.56 |
| blur | 3.19 | 5.69 | 0.56 |
| GaussianBlur | 6.26 | 11.26 | 0.56 |
| cvtColor BGR2XYZ | 1.38 | 2.64 | 0.52 |
| calcHist | 0.46 | 0.90 | 0.51 |
| cvtColor BGR2GRAY | 0.45 | 0.89 | 0.51 |
| cvtColor BGR2HSV | 1.41 | 2.82 | 0.5 |
| LUT | 1.41 | 3.02 | 0.47 |
| addWeighted | 0.40 | 0.86 | 0.47 |
| inRange | 1.47 | 3.19 | 0.46 |
| norm | 0.21 | 0.48 | 0.44 |
| pyrUp | 1.44 | 3.47 | 0.41 |
| multiply | 0.33 | 0.85 | 0.39 |
| resize nearest | 1.59 | 4.11 | 0.39 |
| matchTemplate | 19.62 | 50.73 | 0.39 |
| equalizeHist | 0.71 | 1.86 | 0.38 |
| absdiff | 1.11 | 2.98 | 0.37 |
| cvtColor BGR2YCrCb | 0.91 | 2.52 | 0.36 |
| minMaxLoc | 0.19 | 0.57 | 0.33 |
| medianBlur 3 | 1.60 | 4.85 | 0.33 |
| cvtColor BGR2YUV_I420 | 0.69 | 2.13 | 0.32 |
| filter2D | 1.35 | 4.32 | 0.31 |
| countNonZero | 0.14 | 0.45 | 0.31 |
| dft back | 4.97 | 16.09 | 0.31 |
| dft | 5.32 | 18.57 | 0.29 |
| boxFilter float | 2.27 | 8.49 | 0.27 |
| Sobel | 0.65 | 2.49 | 0.26 |
| dilate | 2.02 | 7.74 | 0.26 |
| sum | 0.16 | 0.64 | 0.25 |
| integral | 0.79 | 3.39 | 0.23 |
| flip | 0.89 | 4.36 | 0.2 |
| morphologyEx | 1.73 | 10.57 | 0.16 |
| erode | 0.77 | 5.15 | 0.15 |
| Scharr | 0.36 | 2.51 | 0.14 |
| subtract | 0.12 | 0.84 | 0.14 |
| min | 0.12 | 0.84 | 0.14 |
| add | 0.12 | 0.85 | 0.14 |
| compare | 0.12 | 0.85 | 0.14 |
| bitwise_xor | 0.12 | 0.86 | 0.14 |
| threshold | 0.07 | 0.76 | 0.092 |
| merge | 0.51 | 8.44 | 0.06 |

<!-- /opencv -->

</details>

### CLBlast

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-clblast-dark.svg">
  <img alt="CLBlast: graphics unit against processor" src="images/speed-clblast-light.svg" width="820">
</picture>

<details><summary>All numbers</summary>

<!-- clblast -->

| Function and size | processor, GFLOPS | graphics unit, GFLOPS | times faster |
|---|---|---|---|
| `SGEMM` 2048 | 64.2 | 113.8 | 1.8 |
| `SGEMM` 1024 | 57.6 | 98.3 | 1.7 |
| `SGEMM` 512 | 56.0 | 82.6 | 1.5 |
| `SSYRK` 1024 | 49.6 | 71.4 | 1.4 |
| `SGEMV` 4096 | 6.7 | 6.5 | 0.97 |
| `SDOT` 16 million | 3.8 | 3.1 | 0.82 |
| `DGEMM` 1024 | 30.0 | 15.1 | 0.5 |

<!-- /clblast -->

</details>

### clBLAS

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-clblas-dark.svg">
  <img alt="clBLAS: graphics unit against processor" src="images/speed-clblas-light.svg" width="820">
</picture>

<details><summary>All numbers</summary>

<!-- clblas -->

| Function and size | processor, GFLOPS | graphics unit, GFLOPS | times faster |
|---|---|---|---|
| `saxpy`, 16 million numbers | 1.0 | 2.6 | 2.6 |
| `ssyrk`, 1024 x 1024 | 46.3 | 34.1 | 0.74 |
| `sgemv`, 4096 x 4096 | 6.0 | 3.5 | 0.58 |
| `dgemm`, 1024 x 1024 | 29.5 | 13.0 | 0.44 |
| `sgemm`, 1024 x 1024 | 60.4 | 15.9 | 0.26 |
| `sgemm`, 2048 x 2048 | 63.8 | 16.3 | 0.26 |

<!-- /clblas -->

</details>

### VkFFT

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-vkfft-dark.svg">
  <img alt="VkFFT: graphics unit against processor" src="images/speed-vkfft-light.svg" width="820">
</picture>

<details><summary>All numbers</summary>

<!-- vkfft -->

| Transform | processor, GFLOPS | graphics unit, GFLOPS | times faster |
|---|---|---|---|
| 1024 x 1024 | 10.3 | 29.4 | 2.9 |
| 65,536 points, 16 times | 8.4 | 17.6 | 2.1 |
| 1,048,576 points | 8.8 | 16.5 | 1.9 |
| 1024 points, 1024 times | 31.3 | 35.0 | 1.1 |
| 2048 x 2048 | 21.1 | 23.2 | 1.1 |
| 128 x 128 x 128 | 21.6 | 20.3 | 0.94 |
| 1024 x 1024, `double` | 9.9 | 8.3 | 0.84 |

<!-- /vkfft -->

</details>

### LightGBM

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-lightgbm-dark.svg">
  <img alt="LightGBM: graphics unit against processor" src="images/speed-lightgbm-light.svg" width="820">
</picture>

<details><summary>All numbers</summary>

<!-- lightgbm -->

| Data | processor, s | graphics unit, s | times faster |
|---|---|---|---|
| 200,000 rows, 200 columns | 4.11 | 3.89 | 1.1 |
| 1,000,000 rows, 28 columns | 4.09 | 4.14 | 0.99 |
| 200,000 rows, 28 columns | 0.66 | 0.97 | 0.68 |

<!-- /lightgbm -->

</details>

### silx

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-silx-dark.svg">
  <img alt="silx: graphics unit against processor" src="images/speed-silx-light.svg" width="820">
</picture>

<details><summary>All numbers</summary>

<!-- silx -->

| Task | processor, ms | graphics unit, ms | times faster |
|---|---|---|---|
| Tomography: filtered back projection | 3700.4 | 188.4 | 20 |
| Tomography: projection, 720 angles | 4314.4 | 220.8 | 20 |
| Statistics of 2048 x 2048 | 222.5 | 24.5 | 9.1 |
| Gaussian blur of 2048 x 2048 | 138.6 | 53.8 | 2.6 |
| SIFT features of 1024 x 1024 | 702.3 | 583.8 | 1.2 |
| Matching the features | 1797.6 | 1589.5 | 1.1 |
| Median 5 x 5 of 2048 x 2048 | 1033.3 | 2904.7 | 0.36 |

<!-- /silx -->

</details>

### OpenMM

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-openmm-dark.svg">
  <img alt="OpenMM: graphics unit against processor" src="images/speed-openmm-light.svg" width="820">
</picture>

<details><summary>All numbers</summary>

<!-- openmm -->

| System | processor, ns per day | graphics unit, ns per day | times faster |
|---|---|---|---|
| Gravity, 8,000 bodies, all pairs | 0.47 | 1.91 | 4.1 |
| Water, 33,840 atoms, PME | 2.72 | 1.48 | 0.54 |
| Protein in water, 8,867 atoms, cutoff | 12.96 | 6.27 | 0.48 |
| Water, 2,661 atoms, PME | 30.55 | 13.09 | 0.43 |
| Water, 12,255 atoms, PME | 7.55 | 3.07 | 0.41 |

<!-- /openmm -->

</details>

### What to expect

- Much calculation for each pixel or number is worth it: blurs with many neighbours, colour science, bilateral filters,
  large matrices and Fourier transforms.
- Little calculation is not: to add two pictures, copy or turn them only moves memory, and both share the same memory.
  OpenCV has its own vector code for most of these.
- The bars that are cut are real times, but the reason is the processor side. ImageMagick gets every single neighbour
  of a pixel through a call of its cache there, for `motion-blur` that takes two and a half minutes for one picture.
  The tomography of silx reads textures, the processor has to calculate what the sampler does in hardware.
- silx has most of its code only for OpenCL, so PoCL runs it on the processor. Its median filter there is in C++ and better.
- CLBlast multiplies matrices 6 times as fast as clBLAS on this graphics unit.

## darktable

| Difference between graphics unit and processor | Pictures |
|---|---|
| none | 41 |
| at most 1 (dE, CIE Lab) | 102 |
| 1 to 2.3, which the eye cannot see | 41 |
| more than 2.3 in some pixels | 9 |

darktable has a limit for 192 of them: how many pixels may differ at all. 155 pictures keep it. In 36 of the others the
pixels differ by at most 2.1, which is rounding. One is clearly above: `0103-almost-all` switches on almost every module,
and its description says that it is not stable across computers. Eight pictures have larger differences within the limits
of darktable. The largest come from modules that calculate in two ways: `highpass`, for example, blurs with 8 box filters
on the processor and with a Gaussian on the graphics unit. Modules without OpenCL code run on the processor, as with
every driver.

darktable does not use beignet by itself, because the old version 1.3 is on its list of bad drivers. To use it, set in
`darktablerc`, or with `--conf` on the command line:

    opencl=TRUE
    clplatform_other=TRUE
    opencl_disable_drivers_blacklist=TRUE

## CLBlast

In 2017 [13 of these programs failed or crashed](https://github.com/CNugteren/CLBlast/issues/231) with beignet 1.3.2 on
the same model of laptop, among them sums, norms and products of matrices. After changes in CLBlast one crash was left.
Now none of them crashes, and the only wrong results are these.

The 265 are in three functions with `half`:

- `HAXPYBATCHED` and `HGEMMBATCHED` get their factors as `half`, but the kernels read them as `float`:
  [correction](https://github.com/CNugteren/CLBlast/pull/687)
- `iHAMAX` is right, but its test throws away the result that it should compare with

## ImageMagick

Packages of ImageMagick are usually built without OpenCL, it needs `--enable-opencl`. It has kernels for 14 operations, 13 of
them are in use. Some calculate something else than its code for the processor, with every driver: `-equalize`, `-function`,
`-local-contrast` and `-modulate` give clearly other pictures, `-resize` a few other pixels. So these are compared with PoCL.

## Errors of this driver that were found

| Program | Error | Corrected in |
|---|---|---|
| darktable | heavy kernels made Linux reset the graphics unit | 2.1.0 |
| darktable | wrong pixels if an image was copied while another kernel with it was prepared | 2.1.0 |
| GEGL | a black picture if a buffer uses constant data of the program in place | 2.1.1 |
| silx | the median filter of a picture of 4 megapixels could make Linux reset the graphics unit | 2.1.2 |
| silx | no textures, because the image format `CL_INTENSITY` was missing: the projection took 3 times as long | 2.1.2 |
| VkFFT | 8,192 numbers did not run: a kernel with all 64 KB of the local memory was refused | 2.1.2 |
| ffmpeg | `deshake` did not compile: a pointer to a vector as one to its elements was an error, not a warning | 2.1.1 |

## Errors of the programs

These do not come from the driver:

- OpenCV 5.1.0: `GaussianBlur` and `sepFilter2D` of `float` with 11, 13, 15, 19 or 21 numbers overwrite their own input.
  [Corrected](https://github.com/opencv/opencv/pull/30735) in 4.x.
- ffmpeg 9.0: `deshake_opencl` does not start, because it keeps the address of a local variable
- GEGL 0.4.72: `gaussian-blur-selective` has another result than on the processor
- PyOpenCL 2026.1.5: `test_get_info` reads `image.image`, which does not exist. Only drivers with another name than those of
  Intel and PoCL get there.
- OpenMM 8.6.1: the AMOEBA multipoles of large systems get wrong forces on hardware with narrow threads, a barrier is
  missing. All other forces are right.
- OpenCV 5.1.0 in Python: `meanStdDev` and `norm` without a mask calculate on the processor and print an error

## Run it again

The scripts are in [tests/programs](../tests/programs), with `--speed` they measure:

    python check-ffmpeg.py   # SECOND_VENDORS=folder with the .icd file of PoCL: all 26 filters
    python check-opencv.py   # needs opencv-python-headless
    python check-gegl.py     # needs gegl and opencv-python-headless
    python check-imagemagick.py   # needs ImageMagick with OpenCL, SECOND_VENDORS as above
    python check-fft.py      # needs pyvkfft, FFTW for --speed
    python check-silx.py     # needs silx, mako and pyopencl, PoCL as the second platform for --speed
    python check-openmm.py   # needs openmm
    python check-blas.py libclBLAS.so   # needs pyopencl
    python check-lightgbm.py
