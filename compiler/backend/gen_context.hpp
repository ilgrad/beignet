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
 * \file gen_context.hpp
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 */

#ifndef __GBE_GEN_CONTEXT_HPP__
#define __GBE_GEN_CONTEXT_HPP__

#include "backend/context.hpp"
#include "backend/gen7_encoder.hpp"
#include "backend/gen_register.hpp"
#include "ir/function.hpp"
#include "ir/liveness.hpp"
#include <string>

namespace gbe {
class Kernel;               // We build this structure
class GenEncoder;           // Helps emitting Gen ISA
class GenRegAllocator;      // Handle the register allocation
class Selection;            // Performs instruction selection
class SelectionInstruction; // Pre-RA Gen instruction
class GenRegister;
typedef enum {
  NO_ERROR,
  REGISTER_ALLOCATION_FAIL,
  REGISTER_SPILL_EXCEED_THRESHOLD,
  REGISTER_SPILL_FAIL,
  REGISTER_SPILL_NO_SPACE,
  OUT_OF_RANGE_IF_ENDIF,
  OUT_OF_RANGE_JUMP,
} CompileErrorCode;

/*! Context is the helper structure to build the Gen ISA or simulation code
   *  from GenIR
   */
class GenContext : public Context {
public:
  /*! Create a new context. name is the name of the function we want to
     *  compile
     */
  GenContext(const ir::Unit &unit, const std::string &name, uint32_t deviceID, bool relaxMath = false);
  /*! Release everything needed */
  virtual ~GenContext(void);
/*! device's max srcatch buffer size */
#define GEN7_SCRATCH_SIZE (12 * KB)
  /*! Start new code generation with specific parameters */
  void startNewCG(uint32_t simdWidth, uint32_t reservedSpillRegs, bool limitRegisterPressure);
  /*! Set the file name for the ASM dump */
  void setASMFileName(const std::string &name) { asmFileName = name; }
  /*! Target device ID*/
  uint32_t deviceID;
  /*! Implements base class */
  virtual bool emitCode(void);
  /*! Align the scratch size to the device's scratch unit size */
  virtual uint32_t alignScratchSize(uint32_t size);
  /*! Get the device's max srcatch size */
  virtual uint32_t getScratchSize(void) { return GEN7_SCRATCH_SIZE; }
  /*! Function we emit code for */
  INLINE const ir::Function &getFunction(void) const { return fn; }
  /*! Simd width chosen for the current function */
  INLINE uint32_t getSimdWidth(void) const { return simdWidth; }
  void clearFlagRegister(void);
  /*! Emit the per-lane stack pointer computation */
  virtual void emitStackPointer(void);
  /*! Double keeps its denormals if the kernel calculates with it */
  void emitDoubleMode(void);
  /*! The execution size and the region width of four double. Ivybridge and
     *  Baytrail count them in halves. */
  virtual uint32_t getDoubleExecWidth(void) const { return 8; }
  /*! Emit the instructions */
  void emitInstructionStream(void);
  /*! Set the correct target values for the branches */
  virtual bool patchBranches(void);
  /*! Forward ir::Function isSpecialReg method */
  INLINE bool isSpecialReg(ir::Register reg) const { return fn.isSpecialReg(reg); }
  /*! Get the liveOut information for the given block */
  INLINE const ir::Liveness::LiveOut &getLiveOut(const ir::BasicBlock *bb) const {
    return this->liveness->getLiveOut(bb);
  }
  /*! Get the LiveIn information for the given block */
  INLINE const ir::Liveness::UEVar &getLiveIn(const ir::BasicBlock *bb) const { return this->liveness->getLiveIn(bb); }

  void loadLaneID(GenRegister dst);
  GenRegister getBlockIP(void);
  void setBlockIP(GenRegister blockip, uint32_t label);
  void collectShifter(GenRegister dest, GenRegister src);
  void loadTopHalf(GenRegister dest, GenRegister src);
  void storeTopHalf(GenRegister dest, GenRegister src);

  void loadBottomHalf(GenRegister dest, GenRegister src);
  void storeBottomHalf(GenRegister dest, GenRegister src);

  void addWithCarry(GenRegister dest, GenRegister src0, GenRegister src1);
  void subWithBorrow(GenRegister dest, GenRegister src0, GenRegister src1);
  void I64Neg(GenRegister high, GenRegister low, GenRegister tmp);
  void I64ABS(GenRegister sign, GenRegister high, GenRegister low, GenRegister tmp, GenRegister flagReg);
  void I64FullAdd(GenRegister high1, GenRegister low1, GenRegister high2, GenRegister low2);
  void I32FullMult(GenRegister high, GenRegister low, GenRegister src0, GenRegister src1);
  void I64FullMult(GenRegister dst1, GenRegister dst2, GenRegister dst3, GenRegister dst4, GenRegister x_high,
                   GenRegister x_low, GenRegister y_high, GenRegister y_low);
  void setFlag(GenRegister flag, GenRegister src);
  void saveFlag(GenRegister dest, int flag, int subFlag);
  void UnsignedI64ToFloat(GenRegister dst, GenRegister high, GenRegister low, GenRegister exp, GenRegister mantissa,
                          GenRegister tmp, GenRegister flag);

  /*! Final Gen ISA emission helper functions */
  void emitLabelInstruction(const SelectionInstruction &insn);
  virtual void emitUnaryInstruction(const SelectionInstruction &insn);
  virtual void emitUnaryWithTempInstruction(const SelectionInstruction &insn);
  virtual void emitBinaryInstruction(const SelectionInstruction &insn);
  virtual void emitSimdShuffleInstruction(const SelectionInstruction &insn);
  virtual void emitBinaryWithTempInstruction(const SelectionInstruction &insn);
  void emitTernaryInstruction(const SelectionInstruction &insn);
  void emitDoubleInstruction(const SelectionInstruction &insn);
  virtual void emitI64MULHIInstruction(const SelectionInstruction &insn);
  virtual void emitI64MADSATInstruction(const SelectionInstruction &insn);
  virtual void emitI64HADDInstruction(const SelectionInstruction &insn);
  virtual void emitI64RHADDInstruction(const SelectionInstruction &insn);
  virtual void emitI64ShiftInstruction(const SelectionInstruction &insn);
  void emitI64ShiftImmInstruction(const SelectionInstruction &insn);
  virtual void emitI64CompareInstruction(const SelectionInstruction &insn);
  virtual void emitI64SATADDInstruction(const SelectionInstruction &insn);
  virtual void emitI64SATSUBInstruction(const SelectionInstruction &insn);
  virtual void emitI64ToFloatInstruction(const SelectionInstruction &insn);
  virtual void emitFloatToI64Instruction(const SelectionInstruction &insn);
  void emitCompareInstruction(const SelectionInstruction &insn);
  void emitJumpInstruction(const SelectionInstruction &insn);
  void emitIndirectMoveInstruction(const SelectionInstruction &insn);
  void emitEotInstruction(const SelectionInstruction &insn);
  virtual void emitBarrierInstruction(const SelectionInstruction &insn);
  void emitMathInstruction(const SelectionInstruction &insn);
  virtual void emitRead64Instruction(const SelectionInstruction &insn);
  virtual void emitWrite64Instruction(const SelectionInstruction &insn);
  void emitUntypedReadInstruction(const SelectionInstruction &insn);
  void emitUntypedWriteInstruction(const SelectionInstruction &insn);
  void emitAtomicInstruction(const SelectionInstruction &insn);
  void emitByteGatherInstruction(const SelectionInstruction &insn);
  uint32_t jump(uint32_t predicate, bool inverse);
  void land(uint32_t from);
  void writeDwords(GenRegister msg, GenRegister bti, GenRegister tmp);
  /*! Writes bytes or words, and does it with dwords if the lanes write neighbours */
  void contiguousWrite(GenRegister msg, GenRegister bti, GenRegister tmp, uint32_t elemSize);
  void scatter3Bytes(GenRegister msg, GenRegister bti, GenRegister tmp);
  void emitByteScatterInstruction(const SelectionInstruction &insn);
  void emitPackByteInstruction(const SelectionInstruction &insn);
  void emitUnpackByteInstruction(const SelectionInstruction &insn);
  virtual void emitUnpackLongInstruction(const SelectionInstruction &insn);
  void emitDWordGatherInstruction(const SelectionInstruction &insn);
  void emitSampleInstruction(const SelectionInstruction &insn);
  void emitVmeInstruction(const SelectionInstruction &insn);
  void emitTypedWriteInstruction(const SelectionInstruction &insn);
  void emitSpillRegInstruction(const SelectionInstruction &insn);
  void emitUnSpillRegInstruction(const SelectionInstruction &insn);
  virtual void emitI64MULInstruction(const SelectionInstruction &insn);
  virtual void emitI64DIVREMInstruction(const SelectionInstruction &insn);
  virtual void emitWorkGroupOpInstruction(const SelectionInstruction &insn);
  virtual void emitSubGroupOpInstruction(const SelectionInstruction &insn);
  void emitPrintfInstruction(const SelectionInstruction &insn);
  void scratchWrite(const GenRegister header, uint32_t offset, uint32_t reg_num, uint32_t reg_type,
                    uint32_t channel_mode);
  void scratchRead(const GenRegister dst, const GenRegister header, uint32_t offset, uint32_t reg_num,
                   uint32_t reg_type, uint32_t channel_mode);
  unsigned beforeMessage(const SelectionInstruction &insn, GenRegister bti, GenRegister flagTemp, GenRegister btiTmp,
                         unsigned desc);
  void afterMessage(const SelectionInstruction &insn, GenRegister bti, GenRegister flagTemp, GenRegister btiTmp,
                    unsigned jip0);
  void emitOBReadInstruction(const SelectionInstruction &insn);
  void emitOBWriteInstruction(const SelectionInstruction &insn);
  void emitMBReadInstruction(const SelectionInstruction &insn);
  void emitMBWriteInstruction(const SelectionInstruction &insn);

  /*! Store the position of each label instruction in the Gen ISA stream */
  map<ir::LabelIndex, uint32_t> labelPos;
  typedef struct LabelPair {
    LabelPair(ir::LabelIndex l0, ir::LabelIndex l1) : l0(l0), l1(l1) {};
    ir::LabelIndex l0;
    ir::LabelIndex l1;
  } LabelPair;
  /*! Store the Gen instructions to patch */
  vector<std::pair<LabelPair, uint32_t>> branchPos3;
  vector<std::pair<ir::LabelIndex, uint32_t>> branchPos2;

  void insertJumpPos(const SelectionInstruction &insn);
  /*! Encode Gen ISA */
  GenEncoder *p;
  /*! Instruction selection on Gen ISA (pre-register allocation) */
  Selection *sel;
  /*! Perform the register allocation */
  GenRegAllocator *ra;
  /*! Indicate if we need to tackle a register pressure issue when
     * regenerating the code
     */
  uint32_t reservedSpillRegs;
  bool limitRegisterPressure;
  bool relaxMath;
  bool getIFENDIFFix(void) const { return ifEndifFix; }
  void setIFENDIFFix(bool fix) { ifEndifFix = fix; }
  /*! Leave room behind every jump for one that goes further than 16 bits */
  bool getLongJumps(void) const { return longJumps; }
  void setLongJumps(bool b) { longJumps = b; }
  /*! There is no SIMD8 version to fall back to, however much is spilled */
  bool isSimd16Only(void) const { return simd16Only; }
  void setSimd16Only(bool b) { simd16Only = b; }
  CompileErrorCode getErrCode() { return errCode; }

protected:
  virtual GenEncoder *generateEncoder(void) { return new Gen7Encoder(this->simdWidth, 7, deviceID); }
  /*! allocate a new curbe register and insert to curbe pool. */
  void allocCurbeReg(ir::Register reg);

  virtual void setA0Content(uint16_t new_a0[16], uint16_t max_offset = 0, int sz = 0);

private:
  CompileErrorCode errCode;
  bool ifEndifFix;
  bool longJumps;
  bool simd16Only;
  uint32_t regSpillTick;
  std::string asmFileName;
  /*! Build the curbe patch list for the given kernel */
  void buildPatchList(void);
  /* Helper for printing the assembly */
  void outputAssembly(FILE *file);
  /*! Calc the group's slm offset from R0.0, to work around HSW SLM bug*/
  virtual void emitSLMOffset(void) {};
  /*! new selection of device */
  virtual void newSelection(void);
  friend class GenRegAllocator; //!< need to access errCode directly.
};

} /* namespace gbe */

#endif /* __GBE_GEN_CONTEXT_HPP__ */
