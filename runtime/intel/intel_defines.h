/* 
 * Copyright © 2012 Intel Corporation
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library. If not, see <http://www.gnu.org/licenses/>.
 *
 * Author: Benjamin Segovia <benjamin.segovia@intel.com>
 */

/*
 Copyright (C) Intel Corp.  2006.  All Rights Reserved.
 Intel funded Tungsten Graphics (http://www.tungstengraphics.com) to
 develop this 3D driver.
 
 Permission is hereby granted, free of charge, to any person obtaining
 a copy of this software and associated documentation files (the
 "Software"), to deal in the Software without restriction, including
 without limitation the rights to use, copy, modify, merge, publish,
 distribute, sublicense, and/or sell copies of the Software, and to
 permit persons to whom the Software is furnished to do so, subject to
 the following conditions:
 
 The above copyright notice and this permission notice (including the
 next paragraph) shall be included in all copies or substantial
 portions of the Software.
 
 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 IN NO EVENT SHALL THE COPYRIGHT OWNER(S) AND/OR ITS SUPPLIERS BE
 LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
 OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
 WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 
 **********************************************************************/
/*
  * Authors:
  *   Keith Whitwell <keith@tungstengraphics.com>
  */
#ifndef __INTEL_DEFINES_H__
#define __INTEL_DEFINES_H__

/* Commands */
#define MI_NOOP 0
#define MI_BATCH_BUFFER_END (0x0A << 23)
#define CMD_LOAD_REGISTER_IMM (0x22 << 23)
#define CMD(PIPELINE, OP, SUB_OP) (3u << 29 | (PIPELINE) << 27 | (OP) << 24 | (SUB_OP) << 16)
#define CMD_STATE_BASE_ADDRESS CMD(0, 1, 1)
#define CMD_PIPELINE_SELECT CMD(1, 1, 4)
#define CMD_MEDIA_VFE_STATE CMD(2, 0, 0)
#define CMD_MEDIA_CURBE_LOAD CMD(2, 0, 1)
#define CMD_MEDIA_INTERFACE_DESCRIPTOR_LOAD CMD(2, 0, 2)
#define CMD_MEDIA_STATE_FLUSH CMD(2, 0, 4)
#define CMD_GPGPU_WALKER CMD(2, 1, 5)
#define CMD_PIPE_CONTROL CMD(3, 2, 0)

#define BASE_ADDRESS_MODIFY 1
#define PIPELINE_SELECT_GPGPU 2
#define VFE_GPGPU_MODE (1 << 2)
#define VFE_BYPASS_GATEWAY (1 << 6)
#define VFE_RESET_GATEWAY_TIMER (1 << 7)

#define PIPE_CONTROL_DC_FLUSH (1 << 5)
#define PIPE_CONTROL_TEXTURE_INVALIDATE (1 << 10)
#define PIPE_CONTROL_RENDER_FLUSH (1 << 12)
#define PIPE_CONTROL_WRITE_TIMESTAMP (3 << 14)
#define PIPE_CONTROL_CS_STALL (1 << 20)
#define PIPE_CONTROL_GLOBAL_GTT (1 << 2) /* in the address */

/* Registers */
#define GEN7_L3SQCREG1 0xB010
#define GEN7_L3CNTLREG2 0xB020
#define GEN7_L3CNTLREG3 0xB024
#define HSW_SCRATCH1 0xB038
#define HSW_ROW_CHICKEN3 0xE49C

/* Memory object control state: use both the L3 and the last level cache */
#define GEN7_CACHE_LLC_L3 3
#define HSW_CACHE_LLC_L3 5

/* Surfaces */
#define I965_SURFACE_1D 0
#define I965_SURFACE_2D 1
#define I965_SURFACE_3D 2
#define I965_SURFACE_BUFFER 4
#define I965_TILEWALK_XMAJOR 0
#define I965_TILEWALK_YMAJOR 1
/* Haswell can exchange the channels, this is the normal order */
#define HSW_CHANNELS_RGBA (4 << 25 | 5 << 22 | 6 << 19 | 7 << 16)

#define I965_SURFACEFORMAT_R32G32B32A32_FLOAT 0x000
#define I965_SURFACEFORMAT_R32G32B32A32_SINT 0x001
#define I965_SURFACEFORMAT_R32G32B32A32_UINT 0x002
#define I965_SURFACEFORMAT_R16G16B16A16_UNORM 0x080
#define I965_SURFACEFORMAT_R16G16B16A16_SINT 0x082
#define I965_SURFACEFORMAT_R16G16B16A16_UINT 0x083
#define I965_SURFACEFORMAT_R16G16B16A16_FLOAT 0x084
#define I965_SURFACEFORMAT_B8G8R8A8_UNORM 0x0C0
#define I965_SURFACEFORMAT_B8G8R8A8_UNORM_SRGB 0x0C1
#define I965_SURFACEFORMAT_R8G8B8A8_UNORM 0x0C7
#define I965_SURFACEFORMAT_R8G8B8A8_UNORM_SRGB 0x0C8
#define I965_SURFACEFORMAT_R8G8B8A8_SINT 0x0CA
#define I965_SURFACEFORMAT_R8G8B8A8_UINT 0x0CB
#define I965_SURFACEFORMAT_R16G16_UNORM 0x0CC
#define I965_SURFACEFORMAT_R16G16_UINT 0x0CF
#define I965_SURFACEFORMAT_R32_SINT 0x0D6
#define I965_SURFACEFORMAT_R32_UINT 0x0D7
#define I965_SURFACEFORMAT_R32_FLOAT 0x0D8
#define I965_SURFACEFORMAT_I32_FLOAT 0x0E3
#define I965_SURFACEFORMAT_L32_FLOAT 0x0E4
#define I965_SURFACEFORMAT_R8G8_UNORM 0x106
#define I965_SURFACEFORMAT_R8G8_UINT 0x109
#define I965_SURFACEFORMAT_R16_UNORM 0x10A
#define I965_SURFACEFORMAT_R16_SINT 0x10C
#define I965_SURFACEFORMAT_R16_UINT 0x10D
#define I965_SURFACEFORMAT_R16_FLOAT 0x10E
#define I965_SURFACEFORMAT_I16_UNORM 0x111
#define I965_SURFACEFORMAT_L16_UNORM 0x112
#define I965_SURFACEFORMAT_I16_FLOAT 0x115
#define I965_SURFACEFORMAT_L16_FLOAT 0x116
#define I965_SURFACEFORMAT_R8_UNORM 0x140
#define I965_SURFACEFORMAT_R8_SINT 0x142
#define I965_SURFACEFORMAT_R8_UINT 0x143
#define I965_SURFACEFORMAT_I8_UNORM 0x145
#define I965_SURFACEFORMAT_L8_UNORM 0x146
#define I965_SURFACEFORMAT_PLANAR_420_8 0x1A5
#define I965_SURFACEFORMAT_RAW 0x1FF

/* Samplers */
#define GEN_MAPFILTER_NEAREST 0
#define GEN_MAPFILTER_LINEAR 1
#define GEN_ADDRESS_ROUNDING_ENABLE_ALL 0x3f
#define GEN_TEXCOORDMODE_WRAP 0
#define GEN_TEXCOORDMODE_MIRROR 1
#define GEN_TEXCOORDMODE_CLAMP 2
#define GEN_TEXCOORDMODE_CLAMP_BORDER 4

#endif /* __INTEL_DEFINES_H__ */
