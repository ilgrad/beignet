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

#ifndef __CL_DEVICE_DATA_H__
#define __CL_DEVICE_DATA_H__

#define INVALID_CHIP_ID -1 /* returned by intel_get_device_id when there is no device */
#define INTEL_VENDOR_ID 0x8086

/* Ivy Bridge (Gen7) */
#define PCI_CHIP_IVYBRIDGE_GT1 0x0152 /* desktop */
#define PCI_CHIP_IVYBRIDGE_GT2 0x0162
#define PCI_CHIP_IVYBRIDGE_M_GT1 0x0156 /* mobile */
#define PCI_CHIP_IVYBRIDGE_M_GT2 0x0166
#define PCI_CHIP_IVYBRIDGE_S_GT1 0x015a /* server */
#define PCI_CHIP_IVYBRIDGE_S_GT2 0x016a
#define PCI_CHIP_BAYTRAIL_T 0x0F31

#define IS_IVB_GT1(id) \
  ((id) == PCI_CHIP_IVYBRIDGE_GT1 || (id) == PCI_CHIP_IVYBRIDGE_M_GT1 || (id) == PCI_CHIP_IVYBRIDGE_S_GT1)
#define IS_IVB_GT2(id) \
  ((id) == PCI_CHIP_IVYBRIDGE_GT2 || (id) == PCI_CHIP_IVYBRIDGE_M_GT2 || (id) == PCI_CHIP_IVYBRIDGE_S_GT2)
#define IS_BAYTRAIL_T(id) ((id) == PCI_CHIP_BAYTRAIL_T)
#define IS_GEN7(id) (IS_IVB_GT1(id) || IS_IVB_GT2(id) || IS_BAYTRAIL_T(id))

/* Haswell (Gen7.5): 0xFFGK. FF is the family (04 normal, 0A Ultrabook, 0C test
 * vehicle, 0D CRW), G is GT1, GT2 or GT3 minus one, K is the kind (2 desktop,
 * 6 mobile, A server, B and E reserved). */
#define HSW_FAMILY(id) (((id) >> 8) & 0xff)
#define HSW_GT(id) ((((id) >> 4) & 0xf) + 1)
#define HSW_KIND(id) ((id) & 0xf)
#define IS_GEN75(id)                                                                                         \
  (((id) & ~0xffff) == 0 && HSW_GT(id) <= 3 &&                                                               \
   (HSW_FAMILY(id) == 0x04 || HSW_FAMILY(id) == 0x0A || HSW_FAMILY(id) == 0x0C || HSW_FAMILY(id) == 0x0D) && \
   (HSW_KIND(id) == 0x2 || HSW_KIND(id) == 0x6 || HSW_KIND(id) == 0xA || HSW_KIND(id) == 0xB || HSW_KIND(id) == 0xE))

#endif /* __CL_DEVICE_DATA_H__ */
