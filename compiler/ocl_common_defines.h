/* The value of a sampler, for kernels, the compiler and the driver */
#ifndef __OCL_COMMON_DEFINES__
#define __OCL_COMMON_DEFINES__

/* Bit 0 */
#define CLK_NORMALIZED_COORDS_FALSE 0x00
#define CLK_NORMALIZED_COORDS_TRUE 0x01
#define __CLK_NORMALIZED_MASK 0x01

/* Bits 1 to 3 */
#define CLK_ADDRESS_NONE 0x00
#define CLK_ADDRESS_CLAMP_TO_EDGE 0x02
#define CLK_ADDRESS_CLAMP 0x04
#define CLK_ADDRESS_REPEAT 0x06
#define CLK_ADDRESS_MIRRORED_REPEAT 0x08
#define __CLK_ADDRESS_MASK 0x0e

/* Bits 4 and 5 */
#define CLK_FILTER_NEAREST 0x10
#define CLK_FILTER_LINEAR 0x20
#define __CLK_FILTER_MASK 0x30

#define __CLK_SAMPLER_MASK 0xff

/* A sampler that is an argument: its number, set at run time */
#define __CLK_SAMPLER_ARG_BITS 8
#define __CLK_SAMPLER_ARG_BASE 14
#define __CLK_SAMPLER_ARG_MASK (((1 << __CLK_SAMPLER_ARG_BITS) - 1) << __CLK_SAMPLER_ARG_BASE)
#define __CLK_SAMPLER_ARG_KEY_BIT (1 << (__CLK_SAMPLER_ARG_BASE + __CLK_SAMPLER_ARG_BITS))

#endif /* __OCL_COMMON_DEFINES__ */
