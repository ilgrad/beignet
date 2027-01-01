# Programs

[Back to the README](../README.md)

Real programs on a ThinkPad X230 (HD Graphics 4000, Fedora 45), on 2027-01-01, with the code that follows version 2.1.0.
Every result is compared with the one of the processor. Where the program itself has another algorithm there, or none,
the same OpenCL program runs on [PoCL](https://portablecl.org), an independent OpenCL for processors.

| Program | Tested | Result |
|---|---|---|
| [darktable](https://www.darktable.org) 5.8.0, photos | its own 193 test pictures | all run on the graphics unit, nearly all differ only by rounding, see below |
| [GEGL](https://gegl.org) 0.4.72, the engine of GIMP | 35 operations | all equal |
| [OpenCV](https://opencv.org) 5.1.0, computer vision | 78 functions, 90 OpenCL programs | all equal |
| [ffmpeg](https://ffmpeg.org) 9.0, video | 26 filters | all equal to PoCL, the 16 that the processor has too are equal to it |
| [CLBlast](https://github.com/CNugteren/CLBlast) 1.7.0, matrices | its own tests of 186 functions against OpenBLAS | 124,457 comparisons right, 265 wrong by errors of CLBlast, see below |

"Equal" allows what rounding causes: one or two steps of 255 for pictures, at most 0.0001 of the largest number for
functions with `float`. Each script has the limits.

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

## Errors of this driver that were found

| Program | Error | Corrected in |
|---|---|---|
| darktable | heavy kernels made Linux reset the graphics unit | 2.1.0 |
| darktable | wrong pixels if an image was copied while another kernel with it was prepared | 2.1.0 |
| GEGL | a black picture if a buffer uses constant data of the program in place | after 2.1.0 |
| ffmpeg | `deshake` did not compile: a pointer to a vector as one to its elements was an error, not a warning | after 2.1.0 |

## Errors of the programs

These happen with PoCL too:

- OpenCV 5.1.0: `GaussianBlur` and `sepFilter2D` of `float` with 11, 13, 15, 19 or 21 numbers overwrite their own input.
  [Corrected](https://github.com/opencv/opencv/pull/30735) in 4.x.
- ffmpeg 9.0: `deshake_opencl` does not start, because it keeps the address of a local variable
- GEGL 0.4.72: `gaussian-blur-selective` has another result than on the processor

## Run it again

The scripts are in [tests/python](../tests/python):

    python check-ffmpeg.py   # SECOND_VENDORS=folder with the .icd file of PoCL: all 26 filters
    python check-opencv.py   # needs opencv-python-headless
    python check-gegl.py     # needs gegl and opencv-python-headless
