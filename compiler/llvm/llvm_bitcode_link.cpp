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
 */

/**
 * \file llvm_bitcode_link.cpp
 * Adds the functions of the OpenCL C library to the kernels of a program
 */

#include "llvm/llvm_gen_backend.hpp"
#include "llvm_includes.hpp"
#include "sys/data_file.hpp"

#include "llvm/IRReader/IRReader.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Transforms/IPO/ExtractGV.h"
#include "llvm/Transforms/IPO/GlobalDCE.h"
#include "llvm/Transforms/IPO/Internalize.h"
#include "llvm/llvm_compat.hpp"

using namespace llvm;

namespace gbe {
template <typename PassT> static void runModulePass(Module &mod, PassT &&pass) {
  LoopAnalysisManager LAM;
  FunctionAnalysisManager FAM;
  CGSCCAnalysisManager CGAM;
  ModuleAnalysisManager MAM;
  PassBuilder PB = makePassBuilder(mod.getContext());
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  ModulePassManager MPM;
  MPM.addPass(std::forward<PassT>(pass));
  MPM.run(mod, MAM);
}

static std::unique_ptr<Module> openLibrary(LLVMContext &context, bool strictMath, std::string &log) {
  const std::string path = dataFile("OCL_BITCODE_LIB_PATH", "beignet.bc");
  SMDiagnostic error;
  // Only the names are read here, the functions follow when they are needed
  std::unique_ptr<Module> library = getLazyIRFileModule(path, error, context);
  if (!library) {
    log += "error: cannot open the OpenCL C library " + path + ": " + error.getMessage().str() + "\n";
    return nullptr;
  }
  GlobalVariable *fastMath = library->getGlobalVariable("__ocl_math_fastpath_flag");
  GBE_ASSERT(fastMath);
  fastMath->setInitializer(ConstantInt::get(Type::getInt32Ty(context), strictMath ? 0 : 1));
  return library;
}

/*! Reads the library functions that are reachable from the kernels */
class FunctionCollector {
public:
  FunctionCollector(const Module &program, Module &library, std::string &log)
      : program(program), library(library), log(log) {}
  /*! Everything that the given function calls */
  bool addCallees(const Function &caller) {
    for (const BasicBlock &block : caller)
      for (const Instruction &insn : block) {
        const auto *call = dyn_cast<CallBase>(&insn);
        if (!call || isa<IntrinsicInst>(call)) continue;
        const std::string name = call->getCalledOperand()->stripPointerCasts()->getName().str();
        if (!add(name)) {
          if (log.empty() || log.back() == '\n') log += "error: undefined function '" + name + "'\n";
          return false;
        }
      }
    return true;
  }
  bool add(const std::string &name) {
    if (!seen.insert(name).second) return true;
    if (Function *function = library.getFunction(name)) {
      if (Error error = function->materialize()) {
        log += "error: damaged OpenCL C library: " + toString(std::move(error)) + "\n";
        return false;
      }
      callDoubleLibrary(*function);
      used.push_back(function);
      return addCallees(*function);
    }
    const Function *function = program.getFunction(name);
    if (!function || function->isDeclaration()) return findIntrinsic(name) != GEN_OCL_NOT_FOUND;
    return addCallees(*function);
  }
  std::vector<GlobalValue *> used; //!< Part of the library
private:
  const Module &program;
  Module &library;
  std::string &log;
  std::set<std::string> seen;
};

/*! The backend makes calls to these from memcpy and memset */
static std::vector<std::string> memoryFunctions() {
  std::vector<std::string> names;
  for (const char *align : {"", "_align"}) {
    for (const char *spaces : {"gg", "gp", "gl", "pg", "pp", "pl", "lg", "lp", "ll", "pc", "gc", "lc"})
      names.push_back(std::string("__gen_memcpy_") + spaces + align);
    for (const char *space : {"p", "g", "l"}) names.push_back(std::string("__gen_memset_") + space + align);
  }
  return names;
}

std::unique_ptr<Module> linkLibrary(const Module &mod, bool strictMath, std::string &log) {
  std::unique_ptr<Module> library = openLibrary(mod.getContext(), strictMath, log);
  if (!library) return nullptr;

  std::set<std::string> entries;
  FunctionCollector functions(mod, *library, log);
  for (const Function &function : mod)
    if (!function.isDeclaration() && isKernelFunction(function)) {
      entries.insert(function.getName().str());
      if (!functions.addCallees(function)) return nullptr;
    }
  for (const std::string &name : memoryFunctions()) {
    entries.insert(name);
    if (!functions.add(name)) {
      log += "error: damaged OpenCL C library: no function " + name + "\n";
      return nullptr;
    }
  }

  // Keep these functions and all variables, forget the rest before it is read
  ExitOnError check("beignet: damaged OpenCL C library: ");
  for (GlobalVariable &variable : library->globals()) {
    check(library->materialize(&variable));
    functions.used.push_back(&variable);
  }
  runModulePass(*library, ExtractGVPass(functions.used, false));
  check(library->materializeAll());

  std::unique_ptr<Module> kernels = CloneModule(mod);
  kernels->setDataLayout(library->getDataLayout()); // other files may have another one
  if (Linker::linkModules(*library, std::move(kernels))) {
    log += "error: a function of the program has the name of a library function\n";
    return nullptr;
  }
  runModulePass(*library,
                InternalizePass([&](const GlobalValue &value) { return entries.count(value.getName().str()) != 0; }));
  runModulePass(*library, GlobalDCEPass());
  return library;
}

} // namespace gbe
