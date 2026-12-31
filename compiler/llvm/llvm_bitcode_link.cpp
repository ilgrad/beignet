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

#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Object/Archive.h"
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

/*! The OpenCL C library: an archive with a module for each source file and an index of the names. Most programs need
   *  one or two of the modules, and to read only the names in all of them takes longer than to compile a small kernel */
class Library {
public:
  Library(LLVMContext &context, bool strictMath) : context(context), strictMath(strictMath) {}
  /*! Reads the index and the first module, which is small and has the data layout */
  Error open(const std::string &path) {
    ErrorOr<std::unique_ptr<MemoryBuffer>> data = MemoryBuffer::getFile(path);
    if (!data) return errorCodeToError(data.getError());
    file = std::move(*data);
    Expected<std::unique_ptr<object::Archive>> opened = object::Archive::create(*file);
    if (!opened) return opened.takeError();
    archive = std::move(*opened);
    for (const object::Archive::Symbol &symbol : archive->symbols()) index.emplace(symbol.getName(), symbol);
    Error error = Error::success();
    const auto first = archive->child_begin(error);
    if (error) return error;
    if (first == archive->child_end()) return createStringError("it is empty");
    return part(*first).takeError();
  }
  /*! Null if the library has no such function */
  Expected<Function *> find(StringRef name) {
    const auto symbol = index.find(name);
    if (symbol == index.end()) return nullptr;
    Expected<object::Archive::Child> child = symbol->second.getMember();
    if (!child) return child.takeError();
    Expected<Module *> module = part(*child);
    if (!module) return module.takeError();
    Function *function = (*module)->getFunction(name);
    if (Error error = function->materialize()) return std::move(error);
    return function;
  }
  std::vector<std::unique_ptr<Module>> parts; //!< The modules in use

private:
  Expected<Module *> part(const object::Archive::Child &child) {
    Module *&known = byOffset[child.getChildOffset()];
    if (known) return known;
    Expected<MemoryBufferRef> data = child.getMemoryBufferRef();
    if (!data) return data.takeError();
    // The functions follow when they are needed
    Expected<std::unique_ptr<Module>> module = getLazyBitcodeModule(*data, context);
    if (!module) return module.takeError();
    if (GlobalVariable *fastMath = (*module)->getGlobalVariable("__ocl_math_fastpath_flag")) {
      fastMath->setInitializer(ConstantInt::get(Type::getInt32Ty(context), strictMath ? 0 : 1));
      fastMath->setLinkage(GlobalValue::LinkOnceODRLinkage); // several modules have it
    }
    parts.push_back(std::move(*module));
    return known = parts.back().get();
  }
  LLVMContext &context;
  const bool strictMath;
  std::unique_ptr<MemoryBuffer> file;
  std::unique_ptr<object::Archive> archive;
  std::unordered_map<std::string_view, object::Archive::Symbol> index;
  std::map<uint64_t, Module *> byOffset;
};

/*! Reads the library functions that are reachable from the kernels */
class FunctionCollector {
public:
  FunctionCollector(const Module &program, Library &library, std::string &log)
      : program(program), library(library), log(log) {}
  /*! Everything that the given function calls */
  bool addCallees(const Function &caller) {
    for (const BasicBlock &block : caller)
      for (const Instruction &insn : block) {
        const auto *call = dyn_cast<CallBase>(&insn);
        if (!call) continue;
        copiesMemory |= isa<MemIntrinsic>(call) || call->hasByValArgument();
        if (isa<IntrinsicInst>(call)) continue;
        const std::string name = call->getCalledOperand()->stripPointerCasts()->getName().str();
        // The passes replace what the library itself does not define
        if (!add(name) && caller.getParent() == &program) {
          if (log.empty() || log.back() == '\n') log += "error: undefined function '" + name + "'\n";
          return false;
        }
      }
    return true;
  }
  bool add(const std::string &name) {
    if (!seen.insert(name).second) return true;
    Expected<Function *> found = library.find(name);
    if (!found) {
      log += "error: damaged OpenCL C library: " + toString(found.takeError()) + "\n";
      return false;
    }
    if (Function *function = *found) {
      callDoubleLibrary(*function);
      used.push_back(function);
      return addCallees(*function);
    }
    const Function *function = program.getFunction(name);
    if (!function || function->isDeclaration()) return findIntrinsic(name) != GEN_OCL_NOT_FOUND;
    return addCallees(*function);
  }
  std::vector<GlobalValue *> used; //!< Part of the library
  bool copiesMemory = false;       //!< There is a memcpy or memset
private:
  const Module &program;
  Library &library;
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
  const std::string path = dataFile("OCL_BITCODE_LIB_PATH", "beignet.a");
  Library library(mod.getContext(), strictMath);
  if (Error error = library.open(path)) {
    log += "error: cannot open the OpenCL C library " + path + ": " + toString(std::move(error)) + "\n";
    return nullptr;
  }

  std::set<std::string> entries;
  FunctionCollector functions(mod, library, log);
  for (const Function &function : mod)
    if (!function.isDeclaration() && isKernelFunction(function)) {
      entries.insert(function.getName().str());
      if (!functions.addCallees(function)) return nullptr;
    }
  if (functions.copiesMemory)
    for (const std::string &name : memoryFunctions()) {
      entries.insert(name);
      if (!functions.add(name)) {
        log += "error: damaged OpenCL C library: no function " + name + "\n";
        return nullptr;
      }
    }

  // Keep these functions and all variables, forget the rest before it is read
  ExitOnError check("beignet: damaged OpenCL C library: ");
  for (std::unique_ptr<Module> &part : library.parts) {
    std::vector<GlobalValue *> used;
    std::copy_if(functions.used.begin(), functions.used.end(), std::back_inserter(used),
                 [&](const GlobalValue *function) { return function->getParent() == part.get(); });
    for (GlobalVariable &variable : part->globals()) {
      check(part->materialize(&variable));
      used.push_back(&variable);
    }
    runModulePass(*part, ExtractGVPass(used, false));
    check(part->materializeAll());
  }

  std::unique_ptr<Module> all = std::move(library.parts.front());
  for (std::unique_ptr<Module> &part : drop_begin(library.parts))
    if (Linker::linkModules(*all, std::move(part))) report_fatal_error("beignet: damaged OpenCL C library");
  std::unique_ptr<Module> kernels = CloneModule(mod);
  kernels->setDataLayout(all->getDataLayout()); // other files may have another one
  if (Linker::linkModules(*all, std::move(kernels))) {
    log += "error: a function of the program has the name of a library function\n";
    return nullptr;
  }
  runModulePass(*all,
                InternalizePass([&](const GlobalValue &value) { return entries.count(value.getName().str()) != 0; }));
  runModulePass(*all, GlobalDCEPass());
  return all;
}

} // namespace gbe
