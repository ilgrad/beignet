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
| surfblur-small-radius | 6.6 | 2.1 | 3.2 |
| colorbalancergb | 5.4 | 1.9 | 2.9 |
| agx | 3.5 | 1.6 | 2.2 |
| agx-sdr-legacy | 6.9 | 3.1 | 2.2 |
| colorbalancergb-ucs | 10.4 | 5.5 | 1.9 |
| coloreq-guided-filter | 6.0 | 3.5 | 1.7 |
| color-harmonizer | 9.2 | 5.5 | 1.7 |
| contrast-texture | 13.5 | 8.3 | 1.6 |
| sigmoid | 9.2 | 5.8 | 1.6 |
| capture-sharpen | 8.9 | 5.7 | 1.6 |
| lensfun | 7.8 | 5.1 | 1.5 |
| denoiseprofile-wavelets | 6.4 | 4.6 | 1.4 |
| filmic-rgb | 1.5 | 1.1 | 1.4 |
| denoise-bilateral | 14.2 | 11.1 | 1.3 |
| diffuse | 10.2 | 9.3 | 1.1 |
| exposure | 0.8 | 0.9 | 0.99 |
| demosaic-fdc | 12.1 | 12.5 | 0.97 |
| defringe | 8.6 | 8.9 | 0.97 |
| blurs | 7.4 | 7.6 | 0.97 |
| multiple-modules | 19.5 | 22.2 | 0.88 |
| denoiseprofile-nlmeans | 17.2 | 19.7 | 0.87 |
| denoise-nlmeans | 11.1 | 13.7 | 0.81 |
| demosaic-xtrans-vng | 4.2 | 5.4 | 0.79 |
| local-contrast | 1.7 | 2.6 | 0.67 |
| hl-reconstruct-filmicrgb | 34.7 | 57.0 | 0.61 |
| retouch-heal | 17.7 | 32.8 | 0.54 |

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
| bilateral-filter | 18356 | 1242 | 15 |
| motion-blur-linear | 2784 | 633 | 4.4 |
| edge-laplace | 938 | 626 | 1.5 |
| alien-map | 402 | 285 | 1.4 |
| snn-mean | 3245 | 2487 | 1.3 |
| vignette | 435 | 392 | 1.1 |
| noise-hsv | 5915 | 5511 | 1.1 |
| color-to-alpha | 486 | 484 | 1 |
| box-blur | 557 | 605 | 0.92 |
| stretch-contrast | 357 | 411 | 0.87 |
| pixelize | 357 | 422 | 0.85 |
| noise-hurl | 434 | 527 | 0.82 |
| levels | 374 | 494 | 0.76 |
| brightness-contrast | 388 | 527 | 0.74 |
| hue-chroma | 929 | 1262 | 0.74 |
| exposure | 354 | 483 | 0.73 |
| posterize | 1047 | 1451 | 0.72 |
| shadows-highlights | 913 | 1273 | 0.72 |
| color-temperature | 231 | 356 | 0.65 |
| mono-mixer | 159 | 249 | 0.64 |
| video-degradation | 166 | 261 | 0.64 |
| invert-linear | 217 | 354 | 0.61 |
| value-invert | 147 | 259 | 0.57 |
| opacity | 142 | 251 | 0.57 |
| texturize-canvas | 166 | 302 | 0.55 |
| red-eye-removal | 141 | 259 | 0.54 |
| color-exchange | 143 | 274 | 0.52 |
| threshold | 96 | 207 | 0.46 |
| oilify | 8346 | 29986 | 0.28 |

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
| motion-blur | 153105 | 513 | 298 |
| rotational-blur | 27458 | 321 | 86 |
| blur | 5774 | 571 | 10 |
| unsharp-wide | 8225 | 855 | 9.6 |
| unsharp | 4266 | 629 | 6.8 |
| modulate | 346 | 77 | 4.5 |
| contrast | 317 | 83 | 3.8 |
| local-contrast | 2670 | 879 | 3 |
| equalize | 719 | 239 | 3 |
| resize-double | 3072 | 1139 | 2.7 |
| despeckle | 2664 | 1251 | 2.1 |
| function | 202 | 109 | 1.9 |
| resize-half | 456 | 325 | 1.4 |
| grayscale | 142 | 138 | 1 |
| wavelet-denoise | 1447 | 7590 | 0.19 |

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
| roberts | 181 | 302 | 1.7 |
| dilation threshold | 63 | 98 | 1.6 |
| erosion | 55 | 82 | 1.5 |
| dilation | 56 | 82 | 1.5 |
| boxblur | 64 | 63 | 0.98 |
| sobel | 145 | 141 | 0.97 |
| prewitt | 146 | 136 | 0.93 |
| boxblur twice | 56 | 40 | 0.71 |
| avgblur | 171 | 75 | 0.44 |
| convolution edges | 223 | 89 | 0.4 |
| convolution blur | 225 | 89 | 0.4 |
| transpose | 707 | 240 | 0.34 |
| transpose flip | 720 | 243 | 0.34 |
| copy | 2002 | 576 | 0.29 |
| avgblur wide | 168 | 43 | 0.26 |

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
| pow | 3.90 | 1.25 | 3.1 |
| resize area | 4.74 | 1.97 | 2.4 |
| bilateralFilter | 33.89 | 17.64 | 1.9 |
| phase | 2.25 | 1.52 | 1.5 |
| warpAffine | 4.83 | 3.68 | 1.3 |
| cvtColor BGR2HLS | 2.94 | 2.44 | 1.2 |
| CLAHE | 4.72 | 3.92 | 1.2 |
| magnitude | 1.78 | 1.57 | 1.1 |
| warpPerspective | 4.70 | 4.24 | 1.1 |
| log | 1.18 | 1.14 | 1 |
| cvtColor BGR2Luv | 4.93 | 4.78 | 1 |
| undistort | 24.17 | 24.46 | 0.99 |
| cvtColor BGR2Lab | 3.74 | 3.80 | 0.98 |
| fastNlMeans | 82.80 | 86.31 | 0.96 |
| resize cubic float | 1.97 | 2.07 | 0.95 |
| adaptiveThreshold | 1.40 | 1.48 | 0.95 |
| exp | 1.11 | 1.20 | 0.93 |
| threshold Otsu | 1.05 | 1.15 | 0.91 |
| meanStdDev | 0.62 | 0.68 | 0.91 |
| pyrDown | 1.45 | 1.61 | 0.9 |
| copyMakeBorder | 0.59 | 0.68 | 0.87 |
| divide float | 1.40 | 1.65 | 0.85 |
| multiply float | 1.41 | 1.69 | 0.83 |
| transpose | 2.36 | 2.93 | 0.81 |
| sqrt | 0.97 | 1.21 | 0.8 |
| gemm | 0.75 | 0.94 | 0.8 |
| split | 1.36 | 1.76 | 0.77 |
| normalize | 0.98 | 1.28 | 0.77 |
| reduce | 0.15 | 0.21 | 0.71 |
| convertScaleAbs | 0.50 | 0.74 | 0.68 |
| Canny | 4.25 | 6.31 | 0.67 |
| Laplacian | 0.73 | 1.12 | 0.65 |
| resize linear | 1.07 | 1.67 | 0.64 |
| GaussianBlur float | 3.07 | 4.89 | 0.63 |
| remap | 5.45 | 8.96 | 0.61 |
| sepFilter2D | 1.95 | 3.25 | 0.6 |
| medianBlur 5 | 3.29 | 5.73 | 0.57 |
| GaussianBlur | 6.29 | 10.96 | 0.57 |
| cvtColor BGR2GRAY | 0.47 | 0.87 | 0.54 |
| cvtColor BGR2XYZ | 1.40 | 2.69 | 0.52 |
| cvtColor BGR2HSV | 1.45 | 2.79 | 0.52 |
| addWeighted | 0.42 | 0.83 | 0.51 |
| calcHist | 0.45 | 0.90 | 0.5 |
| LUT | 1.44 | 2.91 | 0.49 |
| norm | 0.23 | 0.47 | 0.49 |
| inRange | 1.45 | 3.11 | 0.47 |
| multiply | 0.36 | 0.83 | 0.43 |
| pyrUp | 1.48 | 3.50 | 0.42 |
| resize nearest | 1.62 | 3.98 | 0.41 |
| cvtColor BGR2YCrCb | 0.94 | 2.38 | 0.39 |
| equalizeHist | 0.71 | 1.82 | 0.39 |
| matchTemplate | 19.84 | 52.46 | 0.38 |
| cornerHarris | 14.69 | 39.10 | 0.38 |
| absdiff | 1.04 | 2.87 | 0.36 |
| medianBlur 3 | 1.64 | 4.84 | 0.34 |
| blur | 3.31 | 10.01 | 0.33 |
| filter2D | 1.34 | 4.22 | 0.32 |
| dft back | 5.00 | 15.95 | 0.31 |
| countNonZero | 0.14 | 0.45 | 0.31 |
| minMaxLoc | 0.18 | 0.58 | 0.31 |
| cvtColor BGR2YUV_I420 | 0.71 | 2.42 | 0.29 |
| dft | 5.38 | 18.59 | 0.29 |
| boxFilter float | 2.29 | 8.41 | 0.27 |
| Sobel | 0.68 | 2.50 | 0.27 |
| sum | 0.17 | 0.65 | 0.26 |
| dilate | 1.95 | 7.56 | 0.26 |
| integral | 0.81 | 3.25 | 0.25 |
| flip | 0.85 | 4.30 | 0.2 |
| subtract | 0.14 | 0.80 | 0.18 |
| add | 0.14 | 0.81 | 0.17 |
| morphologyEx | 1.72 | 10.21 | 0.17 |
| Scharr | 0.41 | 2.50 | 0.16 |
| compare | 0.13 | 0.84 | 0.15 |
| erode | 0.76 | 4.99 | 0.15 |
| min | 0.12 | 0.81 | 0.15 |
| bitwise_xor | 0.12 | 0.82 | 0.15 |
| threshold | 0.07 | 0.76 | 0.092 |
| merge | 0.52 | 8.34 | 0.062 |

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
| `SGEMM` 2048 | 63.2 | 114.5 | 1.8 |
| `SGEMM` 1024 | 64.0 | 99.6 | 1.6 |
| `SSYRK` 1024 | 53.0 | 71.6 | 1.4 |
| `SGEMM` 512 | 62.2 | 83.6 | 1.3 |
| `SGEMV` 4096 | 6.7 | 7.3 | 1.1 |
| `SDOT` 16 million | 3.5 | 3.4 | 0.97 |
| `DGEMM` 1024 | 29.6 | 14.8 | 0.5 |

<!-- /clblast -->

</details>

### clBLAS

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-clblas-dark.svg">
  <img alt="clBLAS: graphics unit against processor" src="images/speed-clblas-light.svg" width="820">
</picture>

<details><summary>All numbers</summary>

<!-- clblas -->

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
| 1,048,576 points | 8.9 | 16.2 | 1.8 |
| 1024 x 1024 | 17.4 | 29.3 | 1.7 |
| 65,536 points, 16 times | 16.5 | 18.8 | 1.1 |
| 2048 x 2048 | 21.2 | 23.9 | 1.1 |
| 1024 points, 1024 times | 33.0 | 35.8 | 1.1 |
| 128 x 128 x 128 | 21.4 | 20.6 | 0.96 |
| 1024 x 1024, `double` | 10.3 | 8.5 | 0.83 |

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
| 200,000 rows, 200 columns | 4.67 | 3.87 | 1.2 |
| 1,000,000 rows, 28 columns | 4.03 | 3.91 | 1 |
| 200,000 rows, 28 columns | 0.67 | 1.04 | 0.64 |

<!-- /lightgbm -->

</details>

### silx

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-silx-dark.svg">
  <img alt="silx: graphics unit against processor" src="images/speed-silx-light.svg" width="820">
</picture>

<details><summary>All numbers</summary>

<!-- silx -->

<!-- /silx -->

</details>

### OpenMM

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-openmm-dark.svg">
  <img alt="OpenMM: graphics unit against processor" src="images/speed-openmm-light.svg" width="820">
</picture>

<details><summary>All numbers</summary>

<!-- openmm -->

<!-- /openmm -->

</details>

### What to expect

- Much calculation for each pixel or number is worth it: blurs with many neighbours, colour science, bilateral filters,
  large matrices and Fourier transforms.
- Little calculation is not: to add two pictures, copy or turn them only moves memory, and both share the same memory.
  OpenCV has its own vector code for most of these.
- The two bars that are cut are real times, but the reason is the processor side: ImageMagick gets every single neighbour
  of a pixel through a call of its cache there, for `motion-blur` that takes two and a half minutes for one picture.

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
