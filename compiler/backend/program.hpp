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
 * \file program.hpp
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 */

#ifndef __GBE_PROGRAM_HPP__
#define __GBE_PROGRAM_HPP__

#include "gbe.h"
#include "ir/constant.hpp"
#include "ir/image.hpp"
#include "ir/printf.hpp"
#include "ir/sampler.hpp"

#include <map>
#include <memory>
#include <string>

namespace llvm {
class LLVMContext;
class Module;
} // namespace llvm

namespace gbe {
struct BuildOptions;
namespace ir {
class Function;
class Unit;
} /* namespace ir */

/*! Info for the kernel argument */
struct KernelArgument {
  gbe_arg_type type = GBE_ARG_VALUE; //!< Pointer, structure, image, regular value?
  uint32_t size = 0;                 //!< Size of the argument
  uint32_t align = 0;                //!< addr alignment of the argument
  uint8_t bti = 0;                   //!< binding table index for __global buffer
  uint8_t view = 0;                  //!< the same buffer for the sampler, 0 if not needed

  // Strings for arg info.
  struct ArgInfo {
    uint32_t addrSpace = 0;
    std::string typeName;
    std::string accessQual;
    std::string typeQual;
    std::string argName;
    uint32_t typeSize = 0;
  };
  ArgInfo info;
};

/*! Stores the offset where to patch where to patch */
struct PatchInfo {
  INLINE PatchInfo(gbe_curbe_type type, uint32_t subType = 0u, uint32_t offset = 0u)
      : type(uint32_t(type)), subType(subType), offset(offset) {}
  INLINE PatchInfo(void) {}
  uint64_t type : 16;    //!< Type of the patch (see program.h for the list)
  uint64_t subType : 32; //!< Optional sub-type of the patch (see program.h)
  uint64_t offset : 16;  //!< Optional offset to encode
};

/*! We will sort PatchInfo to make binary search */
INLINE bool operator<(PatchInfo i0, PatchInfo i1) {
  if (i0.type != i1.type) return i0.type < i1.type;
  return i0.subType < i1.subType;
}

/*! A compiled kernel */
class Kernel {
public:
  explicit Kernel(const std::string &name = "") : name(name) {}
  /*! Get the offset where to patch. Returns -1 if no patch needed */
  int32_t getCurbeOffset(gbe_curbe_type type, uint32_t subType) const;
  void write(BinaryWriter &out) const;
  void read(BinaryReader &in);
  /*! The sampler sees only the first 128 MB of a buffer. This code reads the same surfaces, then without a format, with
   *  the data port */
  std::string getCodeForLargeBuffers() const;

  std::string name;
  std::string code;             //!< The machine code
  vector<KernelArgument> args;  //!< Each argument
  vector<PatchInfo> patches;    //!< Indicates how to build the curbe, sorted
  uint32_t curbeSize = 0;       //!< Size of the data to push
  uint32_t simdWidth = 0;       //!< SIMD size for the kernel (lane number)
  uint32_t stackSize = 0;       //!< Stack size (0 if unused)
  uint32_t scratchSize = 0;     //!< Scratch memory size (may be 0 if unused)
  bool useSLM = false;          //!< SLM requires a special HW config
  uint32_t globalMemoryBti = 0; //!< surface with all of the memory, 0 if not needed
  uint32_t variablesBti = 0;    //!< surface with the variables of the program, 0 if not needed
  bool useBlocks = false;       //!< it reads or writes blocks of buffers
  uint32_t slmSize = 0;         //!< slm size for kernel variable
  ir::SamplerSet samplerSet;
  ir::ImageSet imageSet;
  ir::PrintfSet printfSet;
  uint32_t compileWgSize[3] = {}; //!< required work group size by kernel attribute.
  bool uniformGroups = false;     //!< all work groups must have the same size
  std::string functionAttributes; //!< function attribute qualifiers combined.
  /*! The order of the dimensions in which the work items fill the threads */
  std::array<uint32_t, 3> laneOrder = {0, 1, 2};
};

/*! A program: LLVM IR (to be linked or compiled), compiled kernels or both */
class Program {
public:
  explicit Program(uint32_t deviceID);
  ~Program();
  Program(const Program &) = delete;
  Program &operator=(const Program &) = delete;

  /*! Replace the LLVM IR */
  void setModule(std::unique_ptr<llvm::LLVMContext> context, std::unique_ptr<llvm::Module> module);
  /*! Add the LLVM IR of another program. False if a function is there twice */
  bool link(const Program &other, std::string &log);
  /*! Compile the LLVM IR. False if that is not possible */
  bool build(const BuildOptions &options, std::string &log);
  /*! Free the LLVM IR, it is not needed after the last build() */
  void releaseModule();
  /*! The LLVM IR as bitcode */
  std::string getBitcode() const;

  uint32_t getKernelNum(void) const { return kernels.size(); }
  const Kernel *getKernel(uint32_t id) const {
    return id < kernels.size() ? std::next(kernels.begin(), id)->second.get() : nullptr;
  }
  const ir::ConstantSet &getConstantSet(void) const { return constantSet; }
  const ir::ConstantSet &getVariableSet(void) const { return variableSet; }

  std::string write() const;
  /*! False if the binary was made for another device or by another version */
  bool read(std::string_view binary);

private:
  /*! Delete the kernels and constants */
  void clear();
  /*! Compile the LLVM IR into the intermediate language of this compiler and that into kernels */
  bool compile(bool optimize, bool structurize, bool relaxMath, const std::string &asmFileName, bool &valid,
               std::string &log);
  std::unique_ptr<Kernel> compileKernel(const ir::Unit &unit, ir::Function &function, bool relaxMath,
                                        const std::string &asmFileName);

  uint32_t deviceID;
  bool branchTooLong = false; //!< A branch did not reach its target in the last compile()
  std::unique_ptr<llvm::LLVMContext> context;
  std::unique_ptr<llvm::Module> module;
  std::map<std::string, std::unique_ptr<Kernel>> kernels;
  ir::ConstantSet constantSet;
  ir::ConstantSet variableSet;
};

} /* namespace gbe */

#endif /* __GBE_PROGRAM_HPP__ */
