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
 * \file printf.hpp
 *
 * A kernel writes the arguments of its printf() calls into a buffer. The driver
 * prints them later with the formats that are stored here.
 */
#ifndef __GBE_IR_PRINTF_HPP__
#define __GBE_IR_PRINTF_HPP__

#include "sys/serialize.hpp"

namespace gbe {
namespace ir {
/* Things about printf info. */
enum {
  PRINTF_LM_NONE,
  PRINTF_LM_HH,
  PRINTF_LM_H,
  PRINTF_LM_L,
  PRINTF_LM_HL,
};

enum {
  PRINTF_CONVERSION_INVALID,
  PRINTF_CONVERSION_D,
  PRINTF_CONVERSION_I,
  PRINTF_CONVERSION_O,
  PRINTF_CONVERSION_U,
  PRINTF_CONVERSION_X,
  PRINTF_CONVERSION_x,
  PRINTF_CONVERSION_F,
  PRINTF_CONVERSION_f,
  PRINTF_CONVERSION_E,
  PRINTF_CONVERSION_e,
  PRINTF_CONVERSION_G,
  PRINTF_CONVERSION_g,
  PRINTF_CONVERSION_A,
  PRINTF_CONVERSION_a,
  PRINTF_CONVERSION_C,
  PRINTF_CONVERSION_S,
  PRINTF_CONVERSION_P
};

/*! One conversion, like "%-8.3v4hlf" */
struct PrintfState {
  char left_justified = 0;
  char sign_symbol = 0; //!< 0 for nothing, 1 for sign, 2 for space.
  char alter_form = 0;
  char zero_padding = 0;
  char vector_n = 0;
  int min_width = 0;
  int precision = 0;
  int length_modifier = 0;
  char conversion_specifier = 0;
  std::string str; //!< the text of a %s
};

enum { PRINTF_SLOT_TYPE_NONE, PRINTF_SLOT_TYPE_STRING, PRINTF_SLOT_TYPE_STATE };

/*! A piece of a format: plain text or a conversion */
struct PrintfSlot {
  PrintfSlot() = default;
  PrintfSlot(const std::string &s) : type(PRINTF_SLOT_TYPE_STRING), str(s) {}
  PrintfSlot(const PrintfState &s) : type(PRINTF_SLOT_TYPE_STATE), state(s) {}
  uint32_t type = PRINTF_SLOT_TYPE_NONE;
  std::string str;
  PrintfState state;
};

class PrintfSet {
public:
  typedef vector<PrintfSlot> PrintfFmt;

  void append(uint32_t num, const PrintfFmt &fmt) {
    GBE_ASSERT(!fmts.contains(num));
    fmts.insert({num, fmt});
  }
  size_t size() const { return fmts.size(); }
  uint8_t getBufBTI() const { return btiBuf; }
  void setBufBTI(uint8_t bti) { btiBuf = bti; }
  /*! Print what a kernel wrote into its buffer */
  void outputPrintf(const void *buffer) const;
  void write(BinaryWriter &out) const;
  void read(BinaryReader &in);

private:
  std::map<uint32_t, PrintfFmt> fmts;
  uint8_t btiBuf = 0;
};
} /* namespace ir */
} /* namespace gbe */

#endif /* __GBE_IR_PRINTF_HPP__ */
