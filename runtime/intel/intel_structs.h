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
 * Copyright 2009 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sub license, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice (including the
 * next paragraph) shall be included in all copies or substantial portions
 * of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.
 * IN NO EVENT SHALL PRECISION INSIGHT AND/OR ITS SUPPLIERS BE LIABLE FOR
 * ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 */
#ifndef __INTEL_STRUCTS_H__
#define __INTEL_STRUCTS_H__

#include <stdint.h>

typedef struct gen7_interface_descriptor {
  struct {
    uint32_t pad6 : 6;
    uint32_t kernel_start_pointer : 26;
  } desc0;

  struct {
    uint32_t pad : 7;
    uint32_t software_exception : 1;
    uint32_t pad2 : 3;
    uint32_t maskstack_exception : 1;
    uint32_t pad3 : 1;
    uint32_t illegal_opcode_exception : 1;
    uint32_t pad4 : 2;
    uint32_t floating_point_mode : 1;
    uint32_t thread_priority : 1;
    uint32_t single_program_flow : 1;
    uint32_t pad5 : 1;
    uint32_t pad6 : 6;
    uint32_t pad7 : 6;
  } desc1;

  struct {
    uint32_t pad : 2;
    uint32_t sampler_count : 3;
    uint32_t sampler_state_pointer : 27;
  } desc2;

  struct {
    uint32_t binding_table_entry_count : 5; /* prefetch entries only */
    uint32_t binding_table_pointer : 27;    /* only 11 bits are used */
  } desc3;

  struct {
    uint32_t curbe_read_offset : 16; /* in GRFs */
    uint32_t curbe_read_len : 16;    /* in GRFs */
  } desc4;

  struct {
    uint32_t group_threads_num : 8; /* 0..64, 0 - no barrier use */
    uint32_t barrier_return_byte : 8;
    uint32_t slm_sz : 5; /* 0..16 - 0K..64K */
    uint32_t barrier_enable : 1;
    uint32_t rounding_mode : 2;
    uint32_t barrier_return_grf_offset : 8;
  } desc5;

  uint32_t desc6; /* unused */
  uint32_t desc7; /* unused */
} gen7_interface_descriptor_t;

typedef struct gen7_surface_state {
  struct {
    uint32_t cube_pos_z : 1;
    uint32_t cube_neg_z : 1;
    uint32_t cube_pos_y : 1;
    uint32_t cube_neg_y : 1;
    uint32_t cube_pos_x : 1;
    uint32_t cube_neg_x : 1;
    uint32_t media_boundary_pixel_mode : 2;
    uint32_t render_cache_rw_mode : 1;
    uint32_t pad1 : 1;
    uint32_t surface_array_spacing : 1;
    uint32_t vertical_line_stride_offset : 1;
    uint32_t vertical_line_stride : 1;
    uint32_t tile_walk : 1;
    uint32_t tiled_surface : 1;
    uint32_t horizontal_alignment : 1;
    uint32_t vertical_alignment : 2;
    uint32_t surface_format : 9;
    uint32_t pad0 : 1;
    uint32_t surface_array : 1;
    uint32_t surface_type : 3;
  } ss0;

  struct {
    uint32_t base_addr;
  } ss1;

  struct {
    uint32_t width : 14;
    uint32_t pad1 : 2;
    uint32_t height : 14;
    uint32_t pad0 : 2;
  } ss2;

  struct {
    uint32_t pitch : 18;
    uint32_t pad0 : 3;
    uint32_t depth : 11;
  } ss3;

  struct {
    uint32_t mulsample_pal_idx : 3;
    uint32_t numer_mulsample : 3;
    uint32_t mss_fmt : 1;
    uint32_t rt_view_extent : 11;
    uint32_t min_array_element : 11;
    uint32_t rt_rotate : 2;
    uint32_t pad0 : 1;
  } ss4;

  struct {
    uint32_t mip_count : 4;
    uint32_t surface_min_load : 4;
    uint32_t pad2 : 6;
    uint32_t coherence_type : 1;
    uint32_t stateless_force_write_thru : 1;
    uint32_t cache_control : 4;
    uint32_t y_offset : 4;
    uint32_t pad0 : 1;
    uint32_t x_offset : 7;
  } ss5;

  uint32_t ss6; /* unused */
  uint32_t ss7; /* order of the channels on Haswell */
} gen7_surface_state_t;

typedef struct gen7_media_surface_state {
  struct {
    uint32_t base_addr;
  } ss0;

  struct {
    uint32_t uv_offset_v_direction : 2;
    uint32_t pic_struct : 2;
    uint32_t width : 14;
    uint32_t height : 14;
  } ss1;

  struct {
    uint32_t tile_mode : 2;
    uint32_t half_pitch_for_chroma : 1;
    uint32_t surface_pitch : 18;
    uint32_t pad1 : 1;
    uint32_t surface_object_control_state : 4;
    uint32_t pad0 : 1;
    uint32_t interleave_chroma : 1;
    uint32_t surface_format : 4;
  } ss2;

  struct {
    uint32_t y_offset_for_u : 14;
    uint32_t pad1 : 2;
    uint32_t x_offset_for_u : 14;
    uint32_t pad0 : 2;
  } ss3;

  struct {
    uint32_t y_offset_for_v : 15;
    uint32_t pad1 : 1;
    uint32_t x_offset_for_v : 14;
    uint32_t pad0 : 2;
  } ss4;

  uint32_t ss5; /* unused */
  uint32_t ss6; /* unused */
  uint32_t ss7; /* unused */
} gen7_media_surface_state_t;

typedef struct gen7_vme_state {
  uint32_t search_path[14];
  uint32_t cost_tables[18]; /* unused */
} gen7_vme_state_t;

typedef struct gen7_sampler_state {
  struct {
    uint32_t aniso_algorithm : 1;
    uint32_t lod_bias : 13;
    uint32_t min_filter : 3;
    uint32_t mag_filter : 3;
    uint32_t mip_filter : 2;
    uint32_t base_level : 5;
    uint32_t pad1 : 1;
    uint32_t lod_preclamp : 1;
    uint32_t default_color_mode : 1;
    uint32_t pad0 : 1;
    uint32_t disable : 1;
  } ss0;

  struct {
    uint32_t cube_control_mode : 1;
    uint32_t shadow_function : 3;
    uint32_t pad : 4;
    uint32_t max_lod : 12;
    uint32_t min_lod : 12;
  } ss1;

  struct {
    uint32_t pad : 5;
    uint32_t default_color_pointer : 27;
  } ss2;

  struct {
    uint32_t r_wrap_mode : 3;
    uint32_t t_wrap_mode : 3;
    uint32_t s_wrap_mode : 3;
    uint32_t pad : 1;
    uint32_t non_normalized_coord : 1;
    uint32_t trilinear_quality : 2;
    uint32_t address_round : 6;
    uint32_t max_aniso : 3;
    uint32_t chroma_key_mode : 1;
    uint32_t chroma_key_index : 2;
    uint32_t chroma_key_enable : 1;
    uint32_t pad0 : 6;
  } ss3;
} gen7_sampler_state_t;

static_assert(sizeof(gen7_interface_descriptor_t) == 32);
static_assert(sizeof(gen7_surface_state_t) == 32);
static_assert(sizeof(gen7_media_surface_state_t) == 32);
static_assert(sizeof(gen7_sampler_state_t) == 16);
static_assert(sizeof(gen7_vme_state_t) == 128);

#endif /* __INTEL_STRUCTS_H__ */
