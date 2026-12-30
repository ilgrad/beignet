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
 * \file program.cpp
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 */

#include "backend/program.hpp"
#include "backend/gen75_context.hpp"
#include "backend/gen_context.hpp"
#include "gen_devices.h"
#include "ir/unit.hpp"
#include "llvm/llvm_to_gen.hpp"
#include "sys/cvar.hpp"

#include <algorithm>
#include <iostream>

#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Linker/Linker.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>

namespace gbe {

BVAR(OCL_OUTPUT_GEN_IR, false);
BVAR(OCL_STRICT_CONFORMANCE, true);
IVAR(OCL_SIMD_WIDTH, 8, 15, 16); // 15: the compiler chooses

int32_t Kernel::getCurbeOffset(gbe_curbe_type type, uint32_t subType) const {
  const PatchInfo patch(type, subType);
  const auto it = std::lower_bound(patches.begin(), patches.end(), patch);
  return it == patches.end() || patch < *it ? -1 : int32_t(it->offset);
}

Program::Program(uint32_t deviceID) : deviceID(deviceID) {}
Program::~Program() { releaseModule(); }

void Program::clear() {
  kernels.clear();
  constantSet = {};
  variableSet = {};
}

void Program::setModule(std::unique_ptr<llvm::LLVMContext> newContext, std::unique_ptr<llvm::Module> newModule) {
  releaseModule();
  context = std::move(newContext);
  module = std::move(newModule);
}

void Program::releaseModule() {
  module.reset(); // a module lives in its context
  context.reset();
}

std::string Program::getBitcode() const {
  std::string bitcode;
  if (module) {
    llvm::raw_string_ostream out(bitcode);
    llvm::WriteBitcodeToFile(*module, out);
  }
  return bitcode;
}

bool Program::link(const Program &other, std::string &log) {
  if (!context) context = std::make_unique<llvm::LLVMContext>();
  // Modules can only be linked within one context, bitcode gets the other one here
  const std::string bitcode = other.getBitcode();
  auto copy = llvm::parseBitcodeFile(llvm::MemoryBufferRef(bitcode, "program"), *context);
  if (!copy) {
    log += "error: cannot link: " + llvm::toString(copy.takeError()) + "\n";
    return false;
  }
  if (!module) {
    module = std::move(*copy);
    return true;
  }
  if (llvm::Linker::linkModules(*module, std::move(*copy))) {
    log += "error: cannot link: a function or variable is defined twice\n";
    return false;
  }
  return true;
}

/*! What a function needs and the device does not have, nullptr if nothing.
   *  fatal: the whole program is wrong, otherwise only this kernel is left out.
   *  Clang accepts double and half for every device, but this one has no code for
   *  them and for some 64-bit operations. */
static const char *unsupportedFeature(const ir::Function &fn, bool &fatal) {
  const char *missingType = NULL, *missing = NULL;
  const auto check = [&missingType](ir::Type type) {
    if (type == ir::TYPE_HALF) missingType = "calculations with half (cl_khr_fp16)";
  };
  const auto checkGroup = [&missing, &check](ir::Type type) {
    if (type == ir::TYPE_S64 || type == ir::TYPE_U64) missing = "group functions with 64-bit values";
    check(type);
  };
  fn.foreachInstruction([&](const ir::Instruction &insn) {
    if (insn.isMemberOf<ir::UnaryInstruction>())
      check(ir::cast<ir::UnaryInstruction>(insn).getType());
    else if (insn.isMemberOf<ir::BinaryInstruction>())
      check(ir::cast<ir::BinaryInstruction>(insn).getType());
    else if (insn.isMemberOf<ir::TernaryInstruction>())
      check(ir::cast<ir::TernaryInstruction>(insn).getType());
    else if (insn.isMemberOf<ir::SelectInstruction>())
      check(ir::cast<ir::SelectInstruction>(insn).getType());
    else if (insn.isMemberOf<ir::CompareInstruction>())
      check(ir::cast<ir::CompareInstruction>(insn).getType());
    else if (insn.isMemberOf<ir::LoadImmInstruction>())
      check(ir::cast<ir::LoadImmInstruction>(insn).getType());
    else if (insn.isMemberOf<ir::LoadInstruction>())
      check(ir::cast<ir::LoadInstruction>(insn).getValueType());
    else if (insn.isMemberOf<ir::StoreInstruction>())
      check(ir::cast<ir::StoreInstruction>(insn).getValueType());
    else if (insn.isMemberOf<ir::WorkGroupInstruction>())
      checkGroup(ir::cast<ir::WorkGroupInstruction>(insn).getType());
    else if (insn.isMemberOf<ir::SubGroupInstruction>())
      checkGroup(ir::cast<ir::SubGroupInstruction>(insn).getType());
    else if (insn.isMemberOf<ir::SimdShuffleInstruction>())
      checkGroup(ir::cast<ir::SimdShuffleInstruction>(insn).getType());
    else if (insn.isMemberOf<ir::ConvertInstruction>()) {
      check(ir::cast<ir::ConvertInstruction>(insn).getSrcType());
      check(ir::cast<ir::ConvertInstruction>(insn).getDstType());
    } else if (insn.isMemberOf<ir::BitCastInstruction>()) {
      check(ir::cast<ir::BitCastInstruction>(insn).getSrcType());
      check(ir::cast<ir::BitCastInstruction>(insn).getDstType());
    }
  });
  // The types belong to extensions that the device does not have, so the
  // program is wrong. The rest is a gap of this driver.
  fatal = missingType != NULL;
  return missingType ? missingType : missing;
}

bool Program::build(bool fastMath, const std::string &asmFileName, std::string &log) {
  clear();
  if (!module) return false;
  const bool relaxMath = fastMath || !OCL_STRICT_CONFORMANCE;
  bool valid = true;
  bool done = compile(true, true, relaxMath, asmFileName, valid, log);
  // An optimization may have made something that the backend does not know
  if (!valid) done = compile(false, true, relaxMath, asmFileName, valid, log);
  // An IF, ELSE or WHILE is too far from its target. Jumps can be longer.
  if (!done && valid && branchTooLong) {
    std::string repeated;
    done = compile(true, false, relaxMath, asmFileName, valid, repeated);
  }
  return done;
}

bool Program::compile(bool optimize, bool structurize, bool relaxMath, const std::string &asmFileName, bool &valid,
                      std::string &log) {
  clear();
  ir::Unit unit;
  unit.setStructurize(structurize);
  std::string messages;
  const bool linked = llvmToGen(unit, *module, optimize, !relaxMath, messages);
  log += messages;
  if (!linked) return false;
  valid = unit.getValid();
  if (!valid) return false;

  constantSet = unit.getConstantSet();
  variableSet = unit.getVariableSet();
  if (OCL_OUTPUT_GEN_IR) std::cout << unit;
  for (const auto &[name, function] : unit.getFunctionSet()) {
    bool fatal = false;
    if (const char *what = unsupportedFeature(*function, fatal)) {
      log +=
          name + (fatal ? ": error: " : ": warning: kernel left out: ") + "this device does not support " + what + "\n";
      if (fatal) return false;
      continue;
    }
    std::unique_ptr<Kernel> kernel = compileKernel(unit, *function, relaxMath, asmFileName);
    if (!kernel) {
      log += name + ": error: the kernel is too large for this device\n";
      return false;
    }
    kernels.emplace(name, std::move(kernel));
  }
  return !kernels.empty() || unit.getFunctionSet().empty();
}

std::unique_ptr<Kernel> Program::compileKernel(const ir::Unit &unit, ir::Function &function, bool relaxMath,
                                               const std::string &asmFileName) {
  // Spilled registers are slow, so try without them first. The second number
  // is the count of registers that are kept free for spilling.
  struct Strategy {
    uint32_t simdWidth, spillRegisters;
  };
  const uint32_t wanted = function.getSimdWidth() != 0 ? function.getSimdWidth()
                          : OCL_SIMD_WIDTH != 15       ? OCL_SIMD_WIDTH
                                                       : 0;
  vector<Strategy> strategies = {{16, 0}, {8, 0}, {8, 8}, {8, 16}};
  if (wanted == 8)
    strategies.erase(strategies.begin());
  else if (wanted == 16)
    strategies = {{16, 0}, {16, 8}, {16, 16}};

  std::unique_ptr<GenContext> context;
  if (IS_GEN75(deviceID))
    context = std::make_unique<Gen75Context>(unit, function.getName(), deviceID, relaxMath);
  else
    context = std::make_unique<GenContext>(unit, function.getName(), deviceID, relaxMath);
  context->setASMFileName(asmFileName);
  context->setSimd16Only(wanted == 16);

  branchTooLong = false;
  for (size_t i = 0; i < strategies.size();) {
    function.setSimdWidth(strategies[i].simdWidth);
    context->startNewCG(strategies[i].simdWidth, strategies[i].spillRegisters, false);
    if (std::unique_ptr<Kernel> kernel = context->compileKernel()) {
      kernel->samplerSet = *function.getSamplerSet();
      kernel->imageSet = *function.getImageSet();
      kernel->printfSet = *function.getPrintfSet();
      kernel->functionAttributes = function.getFunctionAttributes();
      std::copy_n(function.getCompileWorkGroupSize(), 3, kernel->compileWgSize);
      kernel->laneOrder = function.getLaneOrder();
      return kernel;
    }
    function.getImageSet()->clearInfo();
    const CompileErrorCode error = context->getErrCode();
    branchTooLong |= error == OUT_OF_RANGE_IF_ENDIF || error == OUT_OF_RANGE_JUMP;
    // Repeat the same strategy with branches that reach further
    if (error == OUT_OF_RANGE_IF_ENDIF && !context->getIFENDIFFix())
      context->setIFENDIFFix(true);
    else if (error == OUT_OF_RANGE_JUMP && !context->getLongJumps())
      context->setLongJumps(true);
    else
      i++;
  }
  return nullptr;
}

///////////////////////////////////////////////////////////////////////////
// Binaries
///////////////////////////////////////////////////////////////////////////

/* The first byte is the version of the format: change it with every change of
   * write(). The driver also looks for "\1GENC", see cl_program.c. */
static std::string binaryHeader(uint32_t deviceID) {
  return std::string("\4GENC") + (IS_GEN75(deviceID) ? "HSW" : IS_BAYTRAIL_T(deviceID) ? "BYT" : "IVB");
}

void Kernel::write(BinaryWriter &out) const {
  out.write(name);
  out.write(code);
  out.write(uint32_t(args.size()));
  for (const KernelArgument &arg : args) {
    out.write(arg.type);
    out.write(arg.size);
    out.write(arg.align);
    out.write(arg.bti);
    out.write(arg.info.addrSpace);
    out.write(arg.info.typeName);
    out.write(arg.info.accessQual);
    out.write(arg.info.typeQual);
    out.write(arg.info.argName);
    out.write(arg.info.typeSize);
  }
  out.write(uint32_t(patches.size()));
  for (const PatchInfo &patch : patches) {
    out.write(uint32_t(patch.type));
    out.write(uint32_t(patch.subType));
    out.write(uint32_t(patch.offset));
  }
  out.write(curbeSize);
  out.write(simdWidth);
  out.write(stackSize);
  out.write(scratchSize);
  out.write(useSLM);
  out.write(globalMemoryBti);
  out.write(variablesBti);
  out.write(slmSize);
  out.write(compileWgSize);
  out.write(laneOrder);
  out.write(functionAttributes);
  samplerSet.write(out);
  imageSet.write(out);
  printfSet.write(out);
}

void Kernel::read(BinaryReader &in) {
  in.read(name);
  in.read(code);
  args.resize(in.count());
  for (KernelArgument &arg : args) {
    in.read(arg.type);
    in.read(arg.size);
    in.read(arg.align);
    in.read(arg.bti);
    in.read(arg.info.addrSpace);
    in.read(arg.info.typeName);
    in.read(arg.info.accessQual);
    in.read(arg.info.typeQual);
    in.read(arg.info.argName);
    in.read(arg.info.typeSize);
  }
  patches.resize(in.count());
  for (PatchInfo &patch : patches) {
    uint32_t type, subType, offset;
    in.read(type);
    in.read(subType);
    in.read(offset);
    patch = PatchInfo(gbe_curbe_type(type), subType, offset);
  }
  in.read(curbeSize);
  in.read(simdWidth);
  in.read(stackSize);
  in.read(scratchSize);
  in.read(useSLM);
  in.read(globalMemoryBti);
  in.read(variablesBti);
  in.read(slmSize);
  in.read(compileWgSize);
  in.read(laneOrder);
  in.read(functionAttributes);
  samplerSet.read(in);
  imageSet.read(in);
  printfSet.read(in);
}

std::string Program::write() const {
  BinaryWriter out;
  constantSet.write(out);
  variableSet.write(out);
  out.write(uint32_t(kernels.size()));
  for (const auto &[name, kernel] : kernels) kernel->write(out);
  return binaryHeader(deviceID) + out.str();
}

bool Program::read(std::string_view binary) {
  const std::string header = binaryHeader(deviceID);
  if (!binary.starts_with(header)) return false;
  clear();
  BinaryReader in(binary.substr(header.size()));
  constantSet.read(in);
  variableSet.read(in);
  for (uint32_t n = in.count(); n > 0; n--) {
    auto kernel = std::make_unique<Kernel>();
    kernel->read(in);
    std::string name = kernel->name;
    kernels.emplace(std::move(name), std::move(kernel));
  }
  return in.atEnd();
}

} /* namespace gbe */
