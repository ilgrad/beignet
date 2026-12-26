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
 * \file printf.cpp
 */

#include "printf.hpp"
#include <cstdio>
#include <mutex>

namespace gbe {
namespace ir {
/*! What one work item wrote for one printf() */
struct PrintfLog {
  explicit PrintfLog(const char *content) : content(content) {
    [[maybe_unused]] const uint32_t magic = getData<uint32_t>();
    GBE_ASSERT(magic == 0xAABBCCDD);
    size = getData<uint32_t>();
    statementNum = getData<uint32_t>();
  }
  template <typename T> T getData(void) {
    T value;
    std::memcpy(&value, content, sizeof(T));
    content += sizeof(T);
    return value;
  }
  uint32_t size;         //!< Size of this log with this header
  uint32_t statementNum; //!< which printf of the kernel
  const char *content;
};

static void generatePrintfFmtString(const PrintfState &state, std::string &str) {
  char num_str[16];
  str = "%";

  if (state.left_justified) {
    str += "-";
  }

  if (state.sign_symbol == 1) {
    str += "+";
  } else if (state.sign_symbol == 2) {
    str += " ";
  }

  if (state.alter_form) {
    str += "#";
  }

  if (state.zero_padding) {
    str += "0";
  }

  if (state.min_width >= 0) {
    snprintf(num_str, 16, "%d", state.min_width);
    str += num_str;
  }

  if (state.precision >= 0) {
    str += ".";
    snprintf(num_str, 16, "%d", state.precision);
    str += num_str;
  }

  switch (state.length_modifier) {
  case PRINTF_LM_HH: str += "hh"; break;
  case PRINTF_LM_H: str += "h"; break;
  case PRINTF_LM_L: str += "l"; break;
  case PRINTF_LM_HL: str += ""; break;
  default: assert(state.length_modifier == PRINTF_LM_NONE);
  }
}

#define PRINT_SOMETHING(target_ty, conv)              \
  do {                                                \
    if (!vec_i) pf_str = pf_str + std::string(#conv); \
    printf(pf_str.c_str(), log.getData<target_ty>()); \
  } while (0)

static void printOutOneStatement(const PrintfSet::PrintfFmt &fmt, PrintfLog &log) {
  std::string pf_str = "";
  for (auto &slot : fmt) {
    if (slot.type == PRINTF_SLOT_TYPE_STRING) {
      printf("%s", slot.str.c_str());
      continue;
    }
    assert(slot.type == PRINTF_SLOT_TYPE_STATE);

    generatePrintfFmtString(slot.state, pf_str);

    int vec_num;
    vec_num = slot.state.vector_n > 0 ? slot.state.vector_n : 1;

    for (int vec_i = 0; vec_i < vec_num; vec_i++) {
      if (vec_i) printf(",");

      switch (slot.state.conversion_specifier) {
      case PRINTF_CONVERSION_D:
      case PRINTF_CONVERSION_I:
        if (slot.state.length_modifier == PRINTF_LM_L)
          PRINT_SOMETHING(uint64_t, d);
        else
          PRINT_SOMETHING(int, d);
        break;

      case PRINTF_CONVERSION_O:
        if (slot.state.length_modifier == PRINTF_LM_L)
          PRINT_SOMETHING(uint64_t, o);
        else
          PRINT_SOMETHING(int, o);
        break;
      case PRINTF_CONVERSION_U:
        if (slot.state.length_modifier == PRINTF_LM_L)
          PRINT_SOMETHING(uint64_t, u);
        else
          PRINT_SOMETHING(int, u);
        break;
      case PRINTF_CONVERSION_X:
        if (slot.state.length_modifier == PRINTF_LM_L)
          PRINT_SOMETHING(uint64_t, X);
        else
          PRINT_SOMETHING(int, X);
        break;
      case PRINTF_CONVERSION_x:
        if (slot.state.length_modifier == PRINTF_LM_L)
          PRINT_SOMETHING(uint64_t, x);
        else
          PRINT_SOMETHING(int, x);
        break;

      case PRINTF_CONVERSION_C: PRINT_SOMETHING(char, c); break;

      case PRINTF_CONVERSION_F: PRINT_SOMETHING(double, F); break;
      case PRINTF_CONVERSION_f: PRINT_SOMETHING(double, f); break;
      case PRINTF_CONVERSION_E: PRINT_SOMETHING(double, E); break;
      case PRINTF_CONVERSION_e: PRINT_SOMETHING(double, e); break;
      case PRINTF_CONVERSION_G: PRINT_SOMETHING(double, G); break;
      case PRINTF_CONVERSION_g: PRINT_SOMETHING(double, g); break;
      case PRINTF_CONVERSION_A: PRINT_SOMETHING(double, A); break;
      case PRINTF_CONVERSION_a: PRINT_SOMETHING(double, a); break;
      case PRINTF_CONVERSION_P: PRINT_SOMETHING(int, p); break;

      case PRINTF_CONVERSION_S:
        pf_str = pf_str + "s";
        printf(pf_str.c_str(), slot.state.str.c_str());
        break;

      default: assert(0); return;
      }
    }
  }
}

void PrintfSet::outputPrintf(const void *buffer) const {
  static std::mutex mutex; // one kernel after the other
  const std::scoped_lock lock(mutex);
  const char *data = static_cast<const char *>(buffer);
  uint32_t size;
  std::memcpy(&size, data, sizeof(size));
  for (uint32_t offset = sizeof(size); offset < size;) {
    PrintfLog log(data + offset);
    const auto fmt = fmts.find(log.statementNum);
    GBE_ASSERT(fmt != fmts.end());
    printOutOneStatement(fmt->second, log);
    offset += log.size;
  }
}

void PrintfSet::write(BinaryWriter &out) const {
  out.write(btiBuf);
  out.write(uint32_t(fmts.size()));
  for (const auto &[num, fmt] : fmts) {
    out.write(num);
    out.write(uint32_t(fmt.size()));
    for (const PrintfSlot &slot : fmt) {
      const PrintfState &state = slot.state;
      out.write(slot.type);
      out.write(slot.str);
      out.write(state.left_justified);
      out.write(state.sign_symbol);
      out.write(state.alter_form);
      out.write(state.zero_padding);
      out.write(state.vector_n);
      out.write(state.min_width);
      out.write(state.precision);
      out.write(state.length_modifier);
      out.write(state.conversion_specifier);
      out.write(state.str);
    }
  }
}

void PrintfSet::read(BinaryReader &in) {
  in.read(btiBuf);
  for (uint32_t n = in.count(); n > 0; n--) {
    uint32_t num;
    in.read(num);
    PrintfFmt fmt(in.count());
    for (PrintfSlot &slot : fmt) {
      PrintfState &state = slot.state;
      in.read(slot.type);
      in.read(slot.str);
      in.read(state.left_justified);
      in.read(state.sign_symbol);
      in.read(state.alter_form);
      in.read(state.zero_padding);
      in.read(state.vector_n);
      in.read(state.min_width);
      in.read(state.precision);
      in.read(state.length_modifier);
      in.read(state.conversion_specifier);
      in.read(state.str);
    }
    fmts.insert({num, fmt});
  }
}

} /* namespace ir */
} /* namespace gbe */
