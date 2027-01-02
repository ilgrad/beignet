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
 */

/**
 * \file image.hpp
 */
#ifndef __GBE_IR_IMAGE_HPP__
#define __GBE_IR_IMAGE_HPP__

#include "gbe.h"
#include "ir/instruction.hpp" // for ImageInfoKey
#include "ir/register.hpp"
#include "sys/serialize.hpp"

namespace gbe {
namespace ir {

class Context;

/*! The images of a kernel, all of them are kernel arguments. An image has a
   *  binding table index, and the kernel may want to know its size and format:
   *  these come as pushed constants */
class ImageSet {
public:
  /*! Append an image argument */
  void append(Register imageReg, Context *ctx, uint8_t bti);
  /*! The register with a property of an image */
  Register appendInfo(ImageInfoKey key, Context *ctx);
  /*! The driver has to push that property at this offset */
  void setInfoOffset(ImageInfoKey key, uint32_t offset);
  /*! Forget all offsets */
  void clearInfo();
  /*! More surfaces for an image, see ImageInfo. They come from the end of the binding table */
  uint8_t appendView(uint8_t index, int32_t ImageInfo::*view, uint32_t surfaces);
  /*! The kernel does not only use the first number of the pixels of an image */
  void setMoreChannels(uint8_t index);
  /*! The other surfaces must stay below this one */
  int32_t getFirstView(void) const { return firstView; }
  /*! Binding table index */
  uint32_t getIdx(Register imageReg) const;
  size_t getDataSize(void) const { return images.size(); }
  void getData(ImageInfo *infos) const { std::copy(images.begin(), images.end(), infos); }
  void write(BinaryWriter &out) const;
  void read(BinaryReader &in);

private:
  vector<ImageInfo> images;
  int32_t firstView = BTI_MAX_ID + 1;
  map<Register, uint32_t> regMap;     //!< Argument register to position in images
  map<uint16_t, Register> infoRegMap; //!< ImageInfoKey to register
};
} /* namespace ir */
} /* namespace gbe */

#endif /* __GBE_IR_IMAGE_HPP__ */
