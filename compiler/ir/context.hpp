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

/**
 * \file context.hpp
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 */
#ifndef __GBE_IR_CONTEXT_HPP__
#define __GBE_IR_CONTEXT_HPP__

#include "ir/instruction.hpp"
#include "ir/function.hpp"
#include "ir/register.hpp"
#include "ir/immediate.hpp"
#include "ir/unit.hpp"
#include <tuple>

namespace gbe {
namespace ir {

/*! A context allows an easy creation of the functions (instruction stream and
   *  the set of immediates and registers needed for it) and constant arrays
   */
class Context {
public:
  /*! Create a new context for this unit */
  Context(Unit &unit);
  /*! Free resources needed by context */
  virtual ~Context(void);
  /*! Create a new function "name" */
  void startFunction(const std::string &name);
  /*! Close the function */
  void endFunction(void);
  /*! Get the current processed unit */
  INLINE Unit &getUnit(void) { return unit; }
  /*! Get the current processed function */
  Function &getFunction(void);
  /*! Get the current processed block */
  BasicBlock *getBlock(void) { return bb; }
  /*! Set the SIMD width of the function */
  void setSimdWidth(uint32_t width) const {
    GBE_ASSERT(width == 8 || width == 16);
    fn->simdWidth = width;
  }
  /*! Append a new pushed constant */
  void appendPushedConstant(Register reg, const PushLocation &pushed);
  /*! Create a new register with the given family for the current function */
  Register reg(RegisterFamily family, bool uniform = false, gbe_curbe_type curbeType = GBE_GEN_REG, int subType = 0);
  /*! Create a new immediate value */
  INLINE ImmediateIndex newImmediate(const Immediate &imm) { return fn->newImmediate(imm); }
  INLINE ImmediateIndex newIntegerImmediate(int64_t x, Type type) { return this->newImmediate(Immediate(type, x)); }

  /*! Create a new register holding the given value. A LOADI is pushed */
  template <typename T> INLINE Register immReg(T value) {
    GBE_ASSERTM(fn != NULL, "No function currently defined");
    const Immediate imm(value);
    const ImmediateIndex index = fn->newImmediate(imm);
    const RegisterFamily family = getFamily(imm.getType());
    const Register reg = this->reg(family);
    this->LOADI(imm.getType(), reg, index);
    return reg;
  }
  /*! Create a new label for the current function */
  LabelIndex label(void);
  /*! Append a new input register for the function */
  void input(const std::string &name, FunctionArgument::Type type, Register reg, FunctionArgument::InfoFromLLVM &info,
             uint32_t elemSz = 0u, uint32_t align = 0, uint8_t bti = 0);
  /*! Append a new output register for the function */
  /*! Get the immediate value */
  INLINE Immediate getImmediate(ImmediateIndex index) const { return fn->getImmediate(index); }
  /*! Append a new tuple */
  template <typename... Args> INLINE Tuple tuple(Args... args) {
    GBE_ASSERTM(fn != NULL, "No function currently defined");
    return fn->file.appendTuple(args...);
  }
  /*! Make a tuple from an array of register */
  INLINE Tuple arrayTuple(const Register *reg, uint32_t regNum) {
    GBE_ASSERTM(fn != NULL, "No function currently defined");
    return fn->file.appendArrayTuple(reg, regNum);
  }
  /*! Make a tuple from an array of types */
  INLINE Tuple arrayTypeTuple(const ir::Type *type, uint32_t num) {
    GBE_ASSERTM(fn != NULL, "No function currently defined");
    return fn->file.appendArrayTypeTuple((uint8_t *)type, num);
  }
  /*! Append the instruction that the function of the same name makes */
#define DECL_INSN(NAME) \
  template <typename... Args> INLINE void NAME(Args... args) { this->append(gbe::ir::NAME(args...)); }
  DECL_INSN(SEL)
  DECL_INSN(I64MADSAT)
  DECL_INSN(MAD)
  DECL_INSN(BITCAST)
  DECL_INSN(CVT)
  DECL_INSN(SAT_CVT)
  DECL_INSN(F16TO32)
  DECL_INSN(F32TO16)
  DECL_INSN(ATOMIC)
  DECL_INSN(BRA)
  DECL_INSN(IF)
  DECL_INSN(ELSE)
  DECL_INSN(ENDIF)
  DECL_INSN(WHILE)
  DECL_INSN(BREAK)
  DECL_INSN(RET)
  DECL_INSN(LOADI)
  DECL_INSN(LOAD)
  DECL_INSN(STORE)
  DECL_INSN(TYPED_READ)
  DECL_INSN(TYPED_WRITE)
  DECL_INSN(SAMPLE)
  DECL_INSN(SYNC)
  DECL_INSN(LABEL)
  DECL_INSN(READ_ARF)
  DECL_INSN(REGION)
  DECL_INSN(VME)
  DECL_INSN(INDIRECT_MOV)
  DECL_INSN(GET_IMAGE_INFO)
  DECL_INSN(SUBGROUP)
  DECL_INSN(PRINTF)
  DECL_INSN(MBREAD)
  DECL_INSN(MBWRITE)
#undef DECL_INSN

#define DECL_TWO_SRC_INSN(NAME)                                             \
  INLINE void NAME(Type type, Register dst, Register src0, Register src1) { \
    this->ALU2(OP_##NAME, type, dst, src0, src1);                           \
  }
  DECL_TWO_SRC_INSN(POW)
  DECL_TWO_SRC_INSN(MUL)
  DECL_TWO_SRC_INSN(ADD)
  DECL_TWO_SRC_INSN(ADDSAT)
  DECL_TWO_SRC_INSN(SUB)
  DECL_TWO_SRC_INSN(SUBSAT)
  DECL_TWO_SRC_INSN(DIV)
  DECL_TWO_SRC_INSN(REM)
  DECL_TWO_SRC_INSN(SHL)
  DECL_TWO_SRC_INSN(SHR)
  DECL_TWO_SRC_INSN(ASR)
  DECL_TWO_SRC_INSN(OR)
  DECL_TWO_SRC_INSN(XOR)
  DECL_TWO_SRC_INSN(AND)
  DECL_TWO_SRC_INSN(EQ)
  DECL_TWO_SRC_INSN(NE)
  DECL_TWO_SRC_INSN(LE)
  DECL_TWO_SRC_INSN(LT)
  DECL_TWO_SRC_INSN(GE)
  DECL_TWO_SRC_INSN(GT)
  DECL_TWO_SRC_INSN(ORD)
#undef DECL_TWO_SRC_INSN

#define DECL_THREE_SRC_INSN(NAME)                                                          \
  INLINE void NAME(Type type, Register dst, Register src0, Register src1, Register src2) { \
    const Tuple index = this->tuple(src0, src1, src2);                                     \
    this->NAME(type, dst, index);                                                          \
  }
  DECL_THREE_SRC_INSN(SEL);
  DECL_THREE_SRC_INSN(I64MADSAT);
  DECL_THREE_SRC_INSN(MAD);
#undef DECL_THREE_SRC_INSN

  /*! Instructions with only registers */
  INLINE void ALU0(Opcode opcode, Type type, Register dst) { this->append(gbe::ir::ALU0(opcode, type, dst)); }
  INLINE void ALU1(Opcode opcode, Type type, Register dst, Register src) {
    this->append(gbe::ir::ALU1(opcode, type, dst, src));
  }
  INLINE void ALU2(Opcode opcode, Type type, Register dst, Register src0, Register src1) {
    this->append(gbe::ir::ALU2(opcode, type, dst, src0, src1));
  }
  INLINE void MOV(Type type, Register dst, Register src) { this->ALU1(OP_MOV, type, dst, src); }

  void setDBGInfo(DebugInfo in) { DBGInfo = in; }

protected:
  /*! A block must be started with a label */
  void startBlock(void);
  /*! A block must be ended with a branch */
  void endBlock(void);
  /*! Append the instruction in the current basic block */
  void append(const Instruction &insn);
  Unit &unit;                                     //!< A unit is associated to a contect
  Function *fn;                                   //!< Current function we are processing
  BasicBlock *bb;                                 //!< Current basic block we are filling
  static const uint8_t LABEL_IS_POINTED = 1 << 0; //!< Branch is using it
  static const uint8_t LABEL_IS_DEFINED = 1 << 1; //!< Label is defining it
  vector<uint8_t> *usedLabels;
  /*! Functions can be defined recursiely */
  struct StackElem {
    INLINE StackElem(Function *fn, BasicBlock *bb, vector<uint8_t> *usedLabels)
        : fn(fn), bb(bb), usedLabels(usedLabels) {}
    Function *fn;                //!< Function to process
    BasicBlock *bb;              //!< Basic block currently processed
    vector<uint8_t> *usedLabels; //!< Store all labels that are defined
  };
  vector<StackElem> fnStack; //!< Stack of functions still to finish
  DebugInfo DBGInfo;
};

} /* namespace ir */
} /* namespace gbe */

#endif /* __GBE_IR_CONTEXT_HPP__ */
