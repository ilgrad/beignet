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
 * \file llvm_to_gen.cpp
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 */

#include "llvm_includes.hpp"

#include "llvm/llvm_gen_backend.hpp"
#include "llvm/llvm_to_gen.hpp"
#include <llvm/IR/DiagnosticInfo.h>
#include <llvm/IR/DiagnosticPrinter.h>
#include "llvm/Passes/PassBuilder.h"
#include "llvm/IR/IRPrintingPasses.h"
#include "llvm/Analysis/InlineCost.h"
#include "llvm/Transforms/IPO/Inliner.h"
#include "llvm/Transforms/Scalar/InferAddressSpaces.h"
#include "llvm/Transforms/Scalar/LoopUnrollPass.h"
#include "llvm/Transforms/Utils/LCSSA.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "sys/cvar.hpp"
#include "sys/platform.hpp"
#include "ir/unit.hpp"
#include "ir/function.hpp"
#include "ir/structurizer.hpp"

#include <memory>
#include "llvm/llvm_compat.hpp"

namespace gbe {
BVAR(OCL_OUTPUT_CFG, false);
BVAR(OCL_OUTPUT_CFG_ONLY, false);
BVAR(OCL_OUTPUT_CFG_GEN_IR, false);
using namespace llvm;

BVAR(OCL_OUTPUT_LLVM_PASSES, false); // the module after each step

/*! InstCombine of LLVM 23 never ends if a loop variable is a "copysign" with a known sign: it sets the sign to the same
 *  constant again and again. LLVM 24 looks at the old one first. */
struct FoldCopysignPass : OptionalPassInfoMixin<FoldCopysignPass> {
  PreservedAnalyses run(Function &function, FunctionAnalysisManager &) {
    bool changed = false;
    for (Instruction &insn : make_early_inc_range(instructions(function))) {
      auto *call = dyn_cast<IntrinsicInst>(&insn);
      if (!call || call->getIntrinsicID() != Intrinsic::copysign) continue;
      const auto negative =
          computeKnownFPSignBit(call->getArgOperand(1), SimplifyQuery(function.getDataLayout(), call));
      if (!negative) continue;
      IRBuilder<> builder(call);
      Value *value = builder.CreateUnaryIntrinsic(Intrinsic::fabs, call->getArgOperand(0), call);
      if (*negative) value = builder.CreateFNegFMF(value, call);
      call->replaceAllUsesWith(value);
      call->eraseFromParent();
      changed = true;
    }
    if (!changed) return PreservedAnalyses::all();
    PreservedAnalyses preserved;
    preserved.preserveSet<CFGAnalyses>();
    return preserved;
  }
};

/* LLVM 17 dropped the old pass manager for optimizations, but still runs
   * legacy passes. The standard optimizations go through PassRunner::opt, the
   * passes of this backend through PassRunner::legacy. */
class PassRunner {
public:
  PassRunner(Module &mod) : mod(mod), libraryInfo(mod.getTargetTriple()) {
    // kernels have no C library: never create or assume calls to it
    libraryInfo.disableAllFunctions();
    PassRegistry &registry = *PassRegistry::getPassRegistry();
    initializeCore(registry);
    initializeAnalysis(registry);
  }
  /*! Run the optimizations "add" puts into the pass manager */
  template <typename F> void run(F add) {
    LoopAnalysisManager LAM;
    FunctionAnalysisManager FAM;
    CGSCCAnalysisManager CGAM;
    ModuleAnalysisManager MAM;
    PassBuilder PB = makePassBuilder(mod.getContext());
    FAM.registerPass([&] { return TargetLibraryAnalysis(libraryInfo); });
    PB.registerPipelineParsingCallback([](StringRef name, FunctionPassManager &FPM, auto) {
      const bool known = name == "fold-copysign";
      if (known) FPM.addPass(FoldCopysignPass());
      return known;
    });
    PB.registerModuleAnalyses(MAM);
    PB.registerCGSCCAnalyses(CGAM);
    PB.registerFunctionAnalyses(FAM);
    PB.registerLoopAnalyses(LAM);
    PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
    ModulePassManager MPM;
    add(PB, MPM);
    MPM.run(mod, MAM);
    if (OCL_OUTPUT_LLVM_PASSES) mod.print(errs(), nullptr);
  }
  /*! Run a pipeline in the syntax of "opt -passes=" */
  void opt(const std::string &pipeline) {
    run([&](PassBuilder &PB, ModulePassManager &MPM) { parse(PB, MPM, pipeline); });
  }
  static void parse(PassBuilder &PB, ModulePassManager &MPM, const std::string &pipeline) {
    if (Error err = PB.parsePassPipeline(MPM, pipeline)) report_fatal_error(std::move(err));
  }
  /*! Most generic pointers come from one kind of memory */
  void inferAddressSpaces() {
    run([](PassBuilder &, ModulePassManager &MPM) {
      MPM.addPass(createModuleToFunctionPassAdaptor(InferAddressSpacesPass(4u)));
    });
  }
  void inlineAll(void) {
    run([&](PassBuilder &, ModulePassManager &MPM) {
      MPM.addPass(ModuleInlinerWrapperPass(getInlineParams(mod.getContext(), 20000)));
    });
  }
  void legacy(std::initializer_list<Pass *> passes) {
    legacy::PassManager PM;
    for (Pass *pass : passes) {
      PM.add(pass);
      if (OCL_OUTPUT_LLVM_PASSES) PM.add(createPrintModulePass(errs(), pass->getPassName().str()));
    }
    PM.run(mod);
  }

private:
  Module &mod;
  TargetLibraryInfoImpl libraryInfo;
};

static const char *instcombine = "fold-copysign,instcombine<no-verify-fixpoint>";

/*! A read of an image needs no test of a sampler that is a constant */
static void foldConstantSamplers(Function &samplerToInt) {
  for (User *user : make_early_inc_range(samplerToInt.users())) {
    CallInst *toInt = cast<CallInst>(user);
    CallInst *toSampler = dyn_cast<CallInst>(toInt->getArgOperand(0));
    if (!toSampler || toSampler->getCalledFunction()->getName() != "__translate_sampler_initializer") continue;
    toInt->replaceAllUsesWith(toSampler->getArgOperand(0));
    toInt->eraseFromParent();
  }
}

/*! The library has short forms for arguments that are constants */
static void answerIsConstant(Function &isConstant) {
  for (User *user : make_early_inc_range(isConstant.users())) {
    CallInst *call = cast<CallInst>(user);
    call->replaceAllUsesWith(ConstantInt::getBool(call->getContext(), isa<Constant>(call->getArgOperand(0))));
    call->eraseFromParent();
  }
}

/*! The work-group functions of a kernel share a variable, see ocl_work_group.cl */
static void addWorkGroupHalf(Function &half) {
  map<Function *, AllocaInst *> variables;
  for (User *user : make_early_inc_range(half.users())) {
    CallInst *call = cast<CallInst>(user);
    AllocaInst *&variable = variables[call->getFunction()];
    if (variable == nullptr) {
      IRBuilder<> builder(&*call->getFunction()->getEntryBlock().getFirstInsertionPt());
      variable = builder.CreateAlloca(builder.getInt32Ty());
      builder.CreateStore(builder.getInt32(0), variable);
    }
    call->replaceAllUsesWith(variable);
    call->eraseFromParent();
  }
}

static bool isPipe(const Argument &arg) {
  const auto *type = dyn_cast<TargetExtType>(arg.getType());
  return type && type->getName() == "spirv.Pipe";
}

/*! For the hardware a pipe is a buffer. All functions are inlined, so only kernels have arguments that are pipes */
static void passPipesAsBuffers(Module &mod) {
  for (Function &old : make_early_inc_range(mod)) {
    if (old.isDeclaration() || !old.use_empty() || none_of(old.args(), isPipe)) continue;
    PointerType *pointer = PointerType::get(mod.getContext(), 1);
    std::vector<Type *> types;
    for (const Argument &arg : old.args()) types.push_back(isPipe(arg) ? pointer : arg.getType());
    Function *function =
        Function::Create(FunctionType::get(old.getReturnType(), types, false), old.getLinkage(), "", nullptr);
    mod.getFunctionList().insert(old.getIterator(), function);
    function->takeName(&old);
    function->copyAttributesFrom(&old);
    function->copyMetadata(&old, 0);
    function->splice(function->begin(), &old);
    for (Argument &arg : old.args()) {
      Argument *buffer = function->getArg(arg.getArgNo());
      buffer->takeName(&arg);
      if (isPipe(arg))
        for (User *user : make_early_inc_range(arg.users())) { // the functions in ocl_pipe.cl ask for the memory
          user->replaceAllUsesWith(buffer);
          cast<CallInst>(user)->eraseFromParent();
        }
      else
        arg.replaceAllUsesWith(buffer);
    }
    old.eraseFromParent();
  }
}

/*! A kernel with reqd_work_group_size knows the size of its groups, and the range of its local ids */
static void useGroupSize(Function &kernel) {
  const MDNode *sizes = kernel.getMetadata("reqd_work_group_size");
  if (!sizes) return;
  const bool uniform = hasUniformGroups(kernel);
  for (Instruction &insn : make_early_inc_range(instructions(kernel))) {
    auto *call = dyn_cast<CallInst>(&insn);
    if (!call || !call->getCalledFunction()) continue;
    const OCLInstrinsic id = findIntrinsic(call->getCalledFunction()->getName());
    const auto isOneOf = [&](OCLInstrinsic first) { return id >= first && id <= first + 2; };
    const auto size = [&](OCLInstrinsic first) {
      return mdconst::extract<ConstantInt>(sizes->getOperand(id - first))->getValue().zextOrTrunc(32);
    };
    const auto setRange = [&](const APInt &from, const APInt &to) { call->addRangeRetAttr(ConstantRange(from, to)); };
    if (isOneOf(GEN_OCL_GET_LOCAL_ID0))
      setRange(APInt(32, 0), size(GEN_OCL_GET_LOCAL_ID0));
    else if (isOneOf(GEN_OCL_GET_LOCAL_SIZE0) && !uniform) // the last groups may be smaller
      setRange(APInt(32, 1), size(GEN_OCL_GET_LOCAL_SIZE0) + 1);
    else if (isOneOf(GEN_OCL_GET_LOCAL_SIZE0) || isOneOf(GEN_OCL_GET_ENQUEUED_LOCAL_SIZE0)) {
      const OCLInstrinsic first =
          isOneOf(GEN_OCL_GET_LOCAL_SIZE0) ? GEN_OCL_GET_LOCAL_SIZE0 : GEN_OCL_GET_ENQUEUED_LOCAL_SIZE0;
      call->replaceAllUsesWith(ConstantInt::get(kernel.getContext(), size(first)));
      call->eraseFromParent();
    }
  }
}

static void runModulePass(PassRunner &passes, Module &mod, bool optimize, bool strictMath) {
  const std::string IC = instcombine;
  passes.opt("function(verify,simplifycfg,sroa<modify-cfg>,early-cse,lower-expect)");

  if (usesGenericPointers(mod)) {
    passes.inlineAll();
    passes.opt("function(sroa<modify-cfg>,early-cse," + IC + ")");
    passes.inferAddressSpaces();
  }
  passes.legacy({createPreparePass(), createIntrinsicLoweringPass()});
  passes.inlineAll();
  passes.legacy({createStripAttributesPass(false)}); // Strip unsupported attributes and calling conventions.
  passPipesAsBuffers(mod);
  if (Function *samplerToInt = mod.getFunction("__gen_ocl_sampler_to_int")) foldConstantSamplers(*samplerToInt);
  if (Function *isConstant = mod.getFunction("__gen_ocl_is_constant")) answerIsConstant(*isConstant);
  if (Function *half = mod.getFunction("__gen_ocl_work_group_half")) addWorkGroupHalf(*half);

  for (Function &function : mod) useGroupSize(function);

  // The number of a region has to be a constant, and that needs unrolled loops
  if (!optimize && !mod.getFunction("__gen_ocl_region")) {
    passes.opt("globalopt,function(sroa<modify-cfg>," + IC + ",simplifycfg,adce),strip-dead-prototypes");
    return;
  }
  const std::string gvn = "sroa<modify-cfg>,gvn";
  passes.opt("globalopt,ipsccp,deadargelim,function(" + IC +
             ",simplifycfg),"
             "cgscc(function-attrs),function("
             "sroa<modify-cfg>,early-cse,jump-threading,correlated-propagation,simplifycfg," +
             IC +
             ",tailcallelim,simplifycfg,reassociate,"
             "loop-mssa(loop-rotate,licm,simple-loop-unswitch)," +
             IC + ",loop(indvars,loop-idiom,loop-deletion),loop-unroll<O3>," + gvn + ")");

  // FIXME Workaround: we find that CustomLoopUnroll may increase register pressure greatly,
  // and it may even make som cl kernel cannot compile because of limited scratch memory for spill.
  // As we observe this under strict math. So we disable CustomLoopUnroll if strict math is enabled.
  if (!strictMath) {
    // An unrolled inner loop hands its private accesses to its parent, so
    // decide and unroll once per nesting level.
    for (int level = 0; level < 3; level++) {
      passes.run([&](PassBuilder &PB, ModulePassManager &MPM) {
        FunctionPassManager FPM;
        FPM.addPass(LoopSimplifyPass());
        FPM.addPass(LCSSAPass());
        addCustomLoopUnrollPass(FPM);
        FPM.addPass(LoopUnrollPass(LoopUnrollOptions(2)));
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM)));
      });
    }
    passes.opt("function(" + gvn + ")");
  }

  passes.opt("function(sccp," + IC +
             ",jump-threading,correlated-propagation,"
             "dse,adce,simplifycfg," +
             IC + "),strip-dead-prototypes,globaldce,constmerge");
}

BVAR(OCL_OPTIMIZE_PRIVATE, true);
BVAR(OCL_OUTPUT_LLVM_BEFORE_LINK, false);
BVAR(OCL_OUTPUT_LLVM_AFTER_LINK, false);
BVAR(OCL_OUTPUT_LLVM_AFTER_GEN, false);

/*! Collects the messages of the passes */
class MessageCollector : public DiagnosticHandler {
public:
  explicit MessageCollector(std::string &log, bool &failed) : log(log), failed(failed) {}
  bool handleDiagnostics(const DiagnosticInfo &diagnostic) override {
    if (diagnostic.getSeverity() != DS_Remark) { // no remarks about inlining
      raw_string_ostream out(log);
      DiagnosticPrinterRawOStream printer(out);
      diagnostic.print(printer);
      out << "\n";
    }
    failed |= diagnostic.getSeverity() == DS_Error;
    return true;
  }

private:
  std::string &log;
  bool &failed;
};

bool llvmToGen(ir::Unit &unit, Module &module, bool optimize, bool strictMath, std::string &log) {
  if (OCL_OUTPUT_LLVM_BEFORE_LINK) module.print(outs(), nullptr);
  PassRunner(module).legacy({createExpandConstantExprPass()});
  for (Function &function : module) callDoubleLibrary(function);
  std::unique_ptr<Module> linked = linkLibrary(module, strictMath, log);
  if (!linked) return false;
  Module &mod = *linked;
  if (OCL_OUTPUT_LLVM_AFTER_LINK) mod.print(outs(), nullptr);

  bool failed = false;
  mod.getContext().setDiagnosticHandler(std::make_unique<MessageCollector>(log, failed));

  placeVariables(mod, unit);
  PassRunner passes(mod);
  runModulePass(passes, mod, optimize, strictMath);

  passes.legacy({createIntrinsicLoweringPass(),
                 createStripAttributesPass(true)}); // Strip unsupported attributes and calling conventions.
  passes.inlineAll();
  passes.opt("function(sroa<modify-cfg>)");
  if (usesGenericPointers(mod)) passes.inferAddressSpaces();
  replaceVariables(mod, unit);
  passes.legacy({createExpandConstantExprPass(), createLowerPointersPass()});
  if (optimize && OCL_OPTIMIZE_PRIVATE)
    for (Function &function : mod) sharePrivateArrays(function);
  passes.legacy({createLoadStoreOptimizationPass()});
  passes.opt(std::string("function(instsimplify,mem2reg") + (optimize ? ",gvn,slsr,early-cse,instsimplify,dce)" : ")"));
  passes.legacy({createPrintfParserPass(unit),
                 createExpandConstantExprPass(),  // expand ConstantExpr
                 createLowerUnaryOpsPass(),       // fneg/freeze -> forms the backend knows
                 createLowerHalfPass(),           // half -> float
                 createSplitVectorCastsPass(),    // no vectors of integers over 64 bits
                 createScalarizePass(),           // Expand all vector ops
                 createExpandLargeIntegersPass(), // legalize large integer operation
                 createLowerDoubleCastsPass(),    // double <-> other than 32 bits
                 createLowerInt64DivPass()});     // 64-bit / and % with float estimates
  // legalize will generate some silly instructions
  passes.opt(std::string("function(") + instcombine + ",instsimplify)");
  passes.legacy({createExpandConstantExprPass(), // constant prop may generate ConstantExpr
                 createLowerUnaryOpsPass(),      // instcombine forms min/max/... of any width again
                 createSplitVectorCastsPass(),   // instcombine sees char3 as i24 again
                 createPromoteIntegersPass(),    // align integer size to power of two
                 createRemoveGEPPass()});        // Constant prop may generate gep
  // simplify cfg will generate switch-case instruction
  passes.opt("function(early-cse,dce,simplifycfg)");
  for (Function &function : mod) lowerSwitches(function);
  passes.opt("function(lower-switch,unify-loop-exits,instsimplify)");
  for (Function &function : mod) joinChoices(function);
  passes.legacy({createExpandConstantExprPass(), // early-cse folds addresses of constants
                 createLowerUnaryOpsPass(),      // fneg/freeze -> forms the backend knows
                 createLowerHalfPass(),          // instcombine makes operations with half again
                 createSplitVectorCastsPass(),
                 createScalarizePass(), // Expand all vector ops
                 createLowerDoubleCastsPass(), createNarrowInt64MulPass()});
  for (Function &function : mod) sinkLoopUpdates(function);
  if (OCL_OUTPUT_CFG) passes.opt("function(dot-cfg)");
  if (OCL_OUTPUT_CFG_ONLY) passes.opt("function(dot-cfg-only)");
  passes.legacy({createGenPass(unit)});
  mod.getContext().setDiagnosticHandler(std::make_unique<DiagnosticHandler>());
  if (OCL_OUTPUT_LLVM_AFTER_GEN) mod.print(outs(), nullptr);
  if (failed) {
    unit.setValid(false);
    return true;
  }

  for (const auto &[_, function] : unit.getFunctionSet()) {
    function->recordFlow();
    if (unit.getStructurize()) ir::CFGStructurizer(function).StructurizeBlocks();
    if (OCL_OUTPUT_CFG_GEN_IR) function->outputCFG();
  }
  return true;
}
} /* namespace gbe */
