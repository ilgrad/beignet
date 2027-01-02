# Fixed bugs

[Back to the README](../README.md)

The old tests of beignet passed, but random programs did not: one of six to one of three gave a wrong result,
compared bit by bit with the same code compiled by gcc. Most of these bugs are as old as beignet itself.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/wrong-results-dark.svg">
  <img alt="Share of checks with a wrong result, before and now" src="images/wrong-results-light.svg" width="820">
</picture>

<!-- wrong -->

| Check | failed before | fails now |
|---|---|---|
| Random programs, all types (`fuzz-types.py`) | 58 of 190 | 0 of 1,042 |
| Random programs, uint and ulong (`fuzz.py`) | 22 of 141 | 0 of 987 |
| Images (`check-images.py`) | 206 of 4,052 | 0 of 6,916 |
| Integer operations (`check-single-ops.py`) | 17 of 451 | 0 of 451 |
| Math functions (`check-math.py`) | 3 of 168 | 0 of 168 |

<!-- /wrong -->

The random programs were counted when each generator ran for the first time, on the first port to LLVM 23. The other
rows compare the LLVM 14 version. Its image checks are fewer because a failed copy ends a test early.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/bugs-dark.svg">
  <img alt="Fixed bugs by part" src="images/bugs-light.svg" width="820">
</picture>

<!-- bugs -->

| Part | What went wrong | Reason |
|---|---|---|
| Registers and branches | A value was overwritten by another one | Values alive at the same time shared a register (PHI copies) |
| Registers and branches | Values were lost in SIMD lanes that wait | Registers were reused in blocks that some lanes skip or repeat |
| Registers and branches | Loops with a 32-bit multiplication returned 0 | The same free gap of a register was recorded twice |
| Registers and branches | Lanes that had skipped a load got its value | The copy after a predicated load was not predicated |
| Registers and branches | A 64-bit `select` lost half of its lanes | The spill used the predicate of the `select` |
| Registers and branches | 32-bit products were wrong in kernels with more values than registers | The upper half was added to the register alone, not to its copy in memory |
| Registers and branches | A comparison was ignored after a 64-bit operation | The scheduler did not know that the operation writes the flag |
| Registers and branches | Branches longer than about 256 KB did not compile | Their distances have 16 bits, now jumps are used |
| Registers and branches | Loops with `continue` and a later `break` gave wrong results or never ended | A part of the loop was placed behind the code after it, there it destroyed the values of lanes that had left the loop |
| Registers and branches | `isordered` of vectors gave 0 for ordinary numbers | The first of its two comparisons was read from memory before it was stored, when there were more conditions than flag registers |
| Registers and branches | On Haswell, loops with `break` could run for ever | The jump distance of `endif` was 0, it is used when no lane is left |
| Memory and work-groups | The last, smaller work-group overwrote group 0 | Its group number started at 0 |
| Memory and work-groups | Work items ran twice in ranges with several rows and smaller groups at the end | The hardware uses the first group number only in the first row |
| Memory and work-groups | A buffer was not there for the kernel | It was not bound if the kernel did not use its address directly |
| Memory and work-groups | Loads and stores happened in the wrong order | Merged accesses passed others to the same memory |
| Memory and work-groups | A choice between buffers hung the graphics unit | A uniform buffer index was read as one value per lane |
| Memory and work-groups | `__constant` arguments that start inside a buffer read from its beginning | The offset of a sub-buffer and of the memory of the program was ignored |
| Memory and work-groups | A `__constant` buffer written shortly before a kernel had its old content | It was copied when the kernel entered the queue, not when it started |
| Memory and work-groups | Tables of `__constant` pointers read the wrong memory | The pointers were taken for addresses of private memory |
| Memory and work-groups | Constants of large kernels were cut off, kernels with many buffers could not start | Limits of the driver were not checked |
| Memory and work-groups | `work_group_reduce_*`, `work_group_scan_*` and `sub_group_*` destroyed their argument | It shared a register with the messages between the threads |
| Memory and work-groups | `sub_group_scan_*` of a number that is equal in all lanes gave every lane the same result | The result was taken for equal in all lanes too |
| Memory and work-groups | `sub_group_*` functions inside an `if` changed variables of the lanes that do not take part | They wrote all lanes of their registers |
| Memory and work-groups | `sub_group_broadcast` of a number that is equal in all lanes gave garbage | Such a number has only one lane in its register, others were read |
| Memory and work-groups | `barrier(0)` and `barrier(CLK_IMAGE_MEM_FENCE)` did not wait for the other work items | Code was made only for the flags of buffers and local memory |
| Memory and work-groups | Atomics failed if the buffer is chosen at run time | This was not implemented |
| Memory and work-groups | Memory written with one type and read with another could give the old value | The compiler assumed that they are different places, but OpenCL C has the option `-cl-strict-aliasing` for that |
| Integers | Arithmetic with overflow flags gave no code | It was not implemented |
| Integers | `sub_sat(x, constant)` saturated at the wrong place | The negated constant wrapped around |
| Integers | `hadd`, `rhadd`, `abs`, `abs_diff`, `mad_hi`, `mul_hi`, `clz`, `ctz` failed at the edges of their range | Overflow in their own steps, undefined upper halves |
| Integers | `mul_hi`, `mad_hi`, `convert_float` of `long` were wrong inside branches | Only half of the lanes were computed |
| Integers | `mul_hi` and `mad_hi` of `ulong` were too small by 2^32 for some large numbers | The carry of the third addition was dropped |
| Integers | The rotation of a single bit gave 0 | LLVM makes a reversal of 5 bits from it; the driver only knew widths like 8, 16, 32 |
| Integers | `mul24`, `mad24` were wrong if the product overflows | They were computed as signed numbers, which must not overflow in C |
| Integers | `0x80000000` was taken for zero, signs were lost | Negations moved into operations that read them differently |
| Integers | A 64-bit product with a constant like `0x500000004` was wrong | Only its low half was tested for a power of two |
| Vectors and compiler | `char3`, `<256 x i1>` and similar types stopped the compiler or gave wrong results | LLVM makes odd types, they were not split |
| Vectors and compiler | Vector components with a computed number failed | They were not implemented |
| Vectors and compiler | `int3` conditions such as `v.x & 1` could be ignored | Casts to 96 bits were left alone |
| Vectors and compiler | `restrict` pointers could crash the compiler | Hints for the optimizer were not removed |
| Vectors and compiler | Unknown instructions were ignored or stopped the application | Now they are a build error of that program |
| Vectors and compiler | Vectors of 32 bytes and more at an address without alignment had wrong elements | The step from one message to the next was added up twice |
| Vectors and compiler | Vectors of `char` and `short` were stored wrongly at such an address, `long16` crashed the compiler | The message needs a multiple of 4, one instruction can not take 128 values |
| Vectors and compiler | On Haswell, such vectors had only their last 4 bytes, at the wrong place | Each message wrote to the first elements of the result |
| Vectors and compiler | Partly filled vectors could lose elements | The test for an empty element looked at the wrong one |
| Vectors and compiler | Programs with `double`, `half` or 64-bit group functions gave garbage | They were not supported, and nobody was told. Now they work |
| Vectors and compiler | Members of packed structs were read from the wrong place | Their distances were computed instead of taken from LLVM |
| Vectors and compiler | Kernels with 50 or more `volatile` arguments did not compile | Each argument went through private memory twice, with all of the values in registers at the same time |
| Vectors and compiler | `any()` and `all()` of vectors and `dot()` of integer vectors did not compile or crashed the compiler | Clang makes `llvm.vector.reduce` out of them in our library, nothing lowered it |
| Vectors and compiler | Writing an address, `out[i] = (uint)&x`, could write to the wrong memory | The analysis of pointers took the value that is written for the place where it goes |
| Vectors and compiler | Functions with `DontInline` in SPIR-V programs stopped the application | Calls can not stay in a kernel, the attribute was obeyed all the same |
| Vectors and compiler | The difference of two pointers could be a value of another register | The new LLVM cast `ptrtoaddr` was not known and gave no message |
| Vectors and compiler | `prefetch` of `double` and annotated members of structs did not compile | They were left out |
| Vectors and compiler | Comparisons with the constant on the left could be wrong, `0 != x` became `x == 0` | The condition was negated instead of mirrored when the operands changed places |
| Vectors and compiler | `to_global()`, `get_fence()` and comparisons of generic pointers could be wrong | LLVM moved the test for the kind of memory to a pointer that does not have this information |
| Vectors and compiler | Reads and writes at constant offsets could go to a wrong place | The step that removes copies took the constant 48 for the register with the number 48 |
| Vectors and compiler | The same program could give different code each time | The order of some steps depended on memory addresses |
| Vectors and compiler | The short names of `intel_sub_group_*` functions did not exist | A misspelled word |
| Vectors and compiler | The compiler never came to an end for loops with `copysign(x, constant)` | An optimization of LLVM 23 repeats the same change for ever |
| Vectors and compiler | `intel_sub_group_block_write*` stored garbage if its vector was computed | The parts of the vector were not collected before the write |
| Vectors and compiler | A block read after a block write returned the old data | The reads were declared `const`, so the second one was dropped |
| Vectors and compiler | Block writes were rejected for `write_only` images | Only the `read_write` form was declared |
| Vectors and compiler | Media blocks whose rows are not as long as the subgroup read and wrote wrong elements | Rows in the registers of a message begin at powers of two, this was not considered |
| Math | Comparisons with NaN were wrong, seen in `frexp` | `FCMP_UEQ` was lowered incorrectly |
| Math | `frexp`, `cbrt`, `pow`, `nextafter` failed for denormal numbers | LLVM did not know that the hardware flushes them to zero |
| Math | `clamp` with a NaN was wrong | Minimum and maximum were taken in the wrong order |
| Math | `lgamma` of tiny negative numbers was infinite | The formula for tiny numbers was used too late |
| Math | `rootn` was up to 15 ulp off, now 4 | `1/n` was rounded before the power, now the difference is corrected |
| Math | `cbrt(-8)` was +2, `logb`, `tanh`, `asinh` failed for negative numbers | The short formulas of `-cl-fast-relaxed-math` only worked for positive numbers |
| Math | `remainder` with a tiny divisor was wrong | Its steps were flushed to zero |
| Math | `normalize` and `fast_normalize` of a zero or infinite vector gave NaN | Division by the length 0 |
| Math | `normalize` of `double` lost the small parts of vectors longer than 2^500 | They were scaled into the denormal numbers first |
| Math | `mix` was less exact than its formula | The hardware instruction for it rounds more |
| Math | Zeros of `pow`, `sinpi`, `modf` and others had the wrong sign | The sign was left out |
| Math | `sin`, `tan`, `sincos`, `sinpi`, `tanpi`, `atan`, `atanpi`, `ldexp` and `remquo` made +0 of -0 | The sign came from `x < 0`, which is false for -0, or from a sum with +0 |
| Images | Wrong pixels with a constant `CLK_ADDRESS_CLAMP` sampler | A rounding flag was inverted |
| Images | Coordinates just below 0 read a pixel instead of the border | The sampler rounds to 1/256 of a pixel |
| Images | A linear filter mixed too little of the border color into the pixels at the left, upper and front edge | The sampler rounds coordinates in pixels below 0 up, not to the nearest 1/256 |
| Images | `image1d_buffer_t` had a wrong width, and failed on a part of a large buffer | The width of the whole buffer, rounded up, was used |
| Images | 1D images and arrays could not be copied to and from buffers | There were only kernels for 2D and 3D images |
| Images | Mapped images in memory of the application were written back to the wrong rows | The row length of the application was used for the graphics memory |
| Images | Images above 128 MB from memory of the application with gaps between the rows had wrong pixels | They were copied in a special way that did not know the length of a row |
| Images | `image1d_buffer_t` could not be filled, and beyond pixel 8,192 not read, written or copied by the application | It was left out, and one row of the hardware was taken for the whole image |
| Images | `CL_IMAGE_ROW_PITCH` and `CL_IMAGE_SLICE_PITCH` were too large | They were those of the hardware |
| Images | `CLK_RGBA`, `CLK_FLOAT` and the other results of image queries were not declared | They were left out |
| Images | A kernel could read or write wrong pixels while the same image was copied or filled | The copy gave the shared image another format and width for a moment, and a launch prepared at that time took them |
| Images | `clCreateImage2D` and `clCreateImage3D` crashed without a format, images from buffers ignored its access flags | They were not checked |
| Images | Copies between wide images and buffers read wrong pixels or failed with `CL_OUT_OF_RESOURCES` | The copy looked at the image as one with smaller pixels, wider than the 8192 that the sampler can address |
| Runtime | `clFlush` never returned | It waited for commands that wait for an event of the program itself |
| Runtime | A kernel in a queue without order was complete too early | Its event covered only the last part if the size is no multiple of the group size |
| Runtime | Overlapping copies inside a buffer were accepted | Only copies with equal offsets were compared |
| Runtime | Ranges with a billion work items froze the desktop, their results were wrong | They ran as one launch. Linux resets the graphics unit if it does not answer for seconds |
| Runtime | Heavy kernels, such as the blur of darktable, made Linux reset the graphics unit | Ranges were cut by their size only. Now the time of the first parts decides about the next ones |
| Runtime | A group size of 0 crashed the application, other wrong sizes gave a wrong error code | They were not checked |
| Runtime | A kernel that could not start returned an unknown error and lost memory | A missing pair of brackets, no cleanup |
| Runtime | Headers with long names overwrote memory, temporary folders stayed behind | Names were copied without a limit, folders were removed only if all went well |
| Runtime | Linking worked although a function was missing | The compiler reported the failure, the driver did not look at it |
| Runtime | A broken program binary crashed the application | The result of loading it was not checked |
| Runtime | A program that was built again kept its old binary | The stored copy was not deleted |
| Runtime | `clBuildProgram` with a wrong option or a missing function said nothing | The messages of the compiler were lost |
| Runtime | A stray word in the build options crashed the application | Clang took it for the name of a source file |
| Runtime | The callback of a failed build was never called, options of a linked program were not reported | They were left out |
| Runtime | `printf` returned a random number | Its result was never written |
| Runtime | `printf` in programs from SPIR-V printed nothing | The format string was not marked as constant |
| Runtime | A program that was not built yet had 0 kernels instead of an error | Its state was not checked |
| Runtime | `cl_khr_subgroups` was in the list of extensions, but had no macro | It was left out |
| Runtime | `printf` lost memory and blocked the queue | Its memory was not released, and the call waited for the end of the kernel |
| Runtime | A kernel could start before an earlier write of the application had ended | The write counted as submitted before it copied anything |
| Runtime | Released buffers stayed in memory until later kernels were launched | The commands of finished kernels were kept, and with them all their buffers |
| Runtime | A buffer stayed in memory as long as a kernel had it as an argument | `clSetKernelArg` retained it, but the specification forbids this |
| Runtime | Sharing with OpenGL stopped the application for buffers and 3D textures | `abort()` instead of an error code |
| Runtime | Signals could stay blocked in an application with threads | Two threads saved and restored them at the same time |
| Runtime | `CL_PROGRAM_NUM_KERNELS` left half of the answer unwritten | It wrote 4 bytes, the type is `size_t` |
| Runtime | `cl_khr_spir` was announced, but SPIR 1.2 files gave programs without kernels | Their form is that of LLVM 3.2; the extension is not announced any more, SPIR-V has replaced it |
| Runtime | `clEnqueueNativeKernel` failed without buffers, ran before earlier commands and ignored the offset of a sub-buffer | It was a separate path without the checks and the order of other commands |
| Runtime | A buffer, accelerator or image released before its command ended was used after it was freed | The command held no reference |
| Runtime | An `offset + size` beyond the address range passed the checks | The sum wrapped around |
| Runtime | Two threads that mapped the same object could damage its list of mappings | The list was changed without a lock |
| Runtime | A writable image of a plane of an NV12 image could not be created | The flags were tested with `\|` instead of `&` |
| Runtime | `CL_MEM_TYPE` of a 1D buffer image was that of a buffer | The type of the wrong object was returned |
| Runtime | Contradictory access flags of images and sub-buffers were accepted | They were not compared with each other and with the parent |
| Runtime | Invalid programs in the lists of `clCompileProgram` and `clLinkProgram` crashed the application | Only the first argument was checked |
| Runtime | Releasing a queue could block forever if another thread completed a user event | The queue ignored the message as soon as it had no references |
| Runtime | `CL_CONTEXT_REFERENCE_COUNT` was too large, and with several threads a context could stay in memory | The kernels that the driver uses itself were counted as references |
| Runtime | Kernels with a buffer over constant data of the program (`CL_MEM_USE_HOST_PTR`) did nothing, without an error | The graphics unit can only use pages that may be written. Linux refused the launch, now the data is copied |
| Registers and branches | Some items of a thread ran a loop once too often, or took the wrong side of an `if`, at random | Ivy Bridge sometimes branches before a comparison for 16 items is ready for the second 8. Since 2.0.0 the branches used this flag |
| Runtime | Kernels could overtake earlier commands of an ordered queue and read old data | After `clEnqueueMigrateMemObjects` the queue counted one command too few among those that had not reached the graphics unit |
| Runtime | A program with `clRetainProgram` could not be built | Every reference counted as a kernel of the program |
| Runtime | A program of OpenCL C 1.2 that was loaded from its binary ran work-groups of different sizes | The binary did not say that they must be equal |
| Runtime | A range of 2⁶⁴ work-groups never returned from `clEnqueueNDRangeKernel` | The product of the three numbers wrapped to 0, and the search for groups had no end |
| Vectors and compiler | A kernel with all 64 KB of the local memory in variables did not start | The compiler kept 4 bytes free in any case, so that no variable has the address 0 |
| Vectors and compiler | A pointer to a vector as an argument for a pointer to its elements was an error | New versions of Clang reject it, older ones and other drivers only warn. Programs such as ffmpeg rely on it |
| Runtime | A kernel with more than 128 MB of `constant` memory read zeros behind this limit, without an error | The sampler reads it, and its view of a buffer ends there. Such launches use block messages now |
| Runtime | `intel_sub_group_block_read` and `intel_sub_group_block_write` did nothing for buffers of about 192 to 256 MB, 500 MB and some other sizes | These messages count the size in units of 16 bytes and use 28 bits of it, so the hardware took another size |
| Runtime | Long kernels with less than 32,768 hardware threads froze the desktop or made Linux reset the graphics unit | Only ranges with more threads were divided |
| Runtime | After a kernel that never ends, the same program could start it again and again, until the resets ended the desktop session | The driver reported the lost launch and accepted the next one. Now the program gets an error for each further kernel |

<!-- /bugs -->
