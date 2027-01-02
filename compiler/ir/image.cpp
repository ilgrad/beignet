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
 * \file image.cpp
 */
#include "image.hpp"
#include "context.hpp"
#include "ocl_common_defines.h"

namespace gbe {
namespace ir {

void ImageSet::append(Register imageReg, Context *ctx, uint8_t bti) {
  const FunctionArgument *arg = ctx->getFunction().getArg(imageReg);
  GBE_ASSERTM(arg && arg->type == FunctionArgument::IMAGE, "Append an invalid reg to image set.");
  GBE_ASSERTM(!regMap.contains(imageReg), "Append the same image reg twice.");
  regMap.insert({imageReg, uint32_t(images.size())});
  images.push_back({.arg_idx = ctx->getFunction().getArgID(arg),
                    .idx = bti,
                    .wSlot = -1,
                    .hSlot = -1,
                    .depthSlot = -1,
                    .dataTypeSlot = -1,
                    .channelOrderSlot = -1,
                    .layers = 0,
                    .words = 0,
                    .more_channels = false});
}

Register ImageSet::appendInfo(ImageInfoKey key, Context *ctx) {
  if (const auto it = infoRegMap.find(key.data); it != infoRegMap.end()) return it->second;
  const Register reg = ctx->reg(FAMILY_DWORD, true, GBE_CURBE_IMAGE_INFO, key.data);
  infoRegMap.insert({key.data, reg});
  return reg;
}

void ImageSet::setInfoOffset(ImageInfoKey key, uint32_t offset) {
  const auto it =
      std::find_if(images.begin(), images.end(), [&](const ImageInfo &image) { return image.idx == key.index; });
  GBE_ASSERT(it != images.end());
  switch (key.type) {
  case GetImageInfoInstruction::WIDTH: it->wSlot = offset; break;
  case GetImageInfoInstruction::HEIGHT: it->hSlot = offset; break;
  case GetImageInfoInstruction::DEPTH: it->depthSlot = offset; break;
  case GetImageInfoInstruction::CHANNEL_DATA_TYPE: it->dataTypeSlot = offset; break;
  case GetImageInfoInstruction::CHANNEL_ORDER: it->channelOrderSlot = offset; break;
  default: NOT_IMPLEMENTED;
  }
}

void ImageSet::clearInfo() {
  for (ImageInfo &image : images)
    image.wSlot = image.hSlot = image.depthSlot = image.dataTypeSlot = image.channelOrderSlot = -1;
}

uint8_t ImageSet::appendView(uint8_t index, int32_t ImageInfo::*view, uint32_t surfaces) {
  const auto it = std::ranges::find(images, index, &ImageInfo::idx);
  GBE_ASSERT(it != images.end());
  if ((*it).*view == 0) {
    firstView -= surfaces;
    (*it).*view = firstView;
  }
  return (*it).*view;
}

void ImageSet::setMoreChannels(uint8_t index) {
  const auto it = std::ranges::find(images, index, &ImageInfo::idx);
  GBE_ASSERT(it != images.end());
  it->more_channels = true;
}

uint32_t ImageSet::getIdx(Register imageReg) const {
  const auto it = regMap.find(imageReg);
  GBE_ASSERT(it != regMap.end());
  return images[it->second].idx;
}

void ImageSet::write(BinaryWriter &out) const {
  out.write(uint32_t(images.size()));
  for (const ImageInfo &image : images) out.write(image);
}

void ImageSet::read(BinaryReader &in) {
  images.resize(in.count());
  for (ImageInfo &image : images) in.read(image);
}

} /* namespace ir */
} /* namespace gbe */
