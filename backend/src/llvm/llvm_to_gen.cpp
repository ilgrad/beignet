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
#include "llvm/Transforms/Scalar/LoopUnrollPass.h"
#include "llvm/Transforms/Utils/LCSSA.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "sys/cvar.hpp"
#include "sys/platform.hpp"
#include "ir/unit.hpp"
#include "ir/function.hpp"
#include "ir/structurizer.hpp"

#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <memory>

namespace gbe
{
  BVAR(OCL_OUTPUT_CFG, false);
  BVAR(OCL_OUTPUT_CFG_ONLY, false);
  BVAR(OCL_OUTPUT_CFG_GEN_IR, false);
  using namespace llvm;

  BVAR(OCL_OUTPUT_LLVM_PASSES, false); // the module after each step

  /* LLVM 17 dropped the old pass manager for optimizations, but still runs
   * legacy passes. The standard optimizations go through PassRunner::opt, the
   * passes of this backend through PassRunner::legacy. */
  class PassRunner
  {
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
      LoopAnalysisManager LAM; FunctionAnalysisManager FAM;
      CGSCCAnalysisManager CGAM; ModuleAnalysisManager MAM;
      PassBuilder PB;
      FAM.registerPass([&] { return TargetLibraryAnalysis(libraryInfo); });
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
      if (Error err = PB.parsePassPipeline(MPM, pipeline))
        report_fatal_error(std::move(err));
    }
    void inlineAll(void) {
      run([](PassBuilder &, ModulePassManager &MPM) {
        MPM.addPass(ModuleInlinerWrapperPass(getInlineParams(20000)));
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

  static const char *instcombine = "instcombine<no-verify-fixpoint>";

  static void runModulePass(PassRunner &passes, int optLevel, bool strictMath)
  {
    const std::string IC = instcombine;
    passes.opt("function(verify,simplifycfg,sroa<modify-cfg>,early-cse,lower-expect)");

    passes.legacy({createIntrinsicLoweringPass(),
                   createBarrierNodupPass(false)});  // remove noduplicate fnAttr before inlining.
    passes.inlineAll();
    passes.legacy({createBarrierNodupPass(true),     // restore noduplicate fnAttr after inlining.
                   createStripAttributesPass(false), // Strip unsupported attributes and calling conventions.
                   createSamplerFixPass()});

    const std::string sroa = optLevel > 0 ? "sroa<modify-cfg>," : "";
    const std::string gvn = optLevel > 0 ? "sroa<modify-cfg>,gvn" : "verify";
    passes.opt("globalopt,ipsccp,deadargelim,function(" + IC + ",simplifycfg),"
               "cgscc(function-attrs),function(" + sroa +
               "early-cse,jump-threading,correlated-propagation,simplifycfg," + IC +
               ",tailcallelim,simplifycfg,reassociate,"
               "loop-mssa(loop-rotate,licm,simple-loop-unswitch)," + IC +
               ",loop(indvars,loop-idiom,loop-deletion),loop-unroll<O3>," + gvn + ")");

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

    passes.opt("function(memcpyopt,sccp," + IC + ",jump-threading,correlated-propagation,"
               "dse,adce,simplifycfg," + IC + "),strip-dead-prototypes" +
               (optLevel > 0 ? ",globaldce,constmerge" : ""));
  }

#define OUTPUT_BITCODE(STAGE, MOD)  do {         \
   if (OCL_OUTPUT_LLVM_##STAGE)                  \
     (MOD).print(*o, nullptr);                   \
 }while(0)

  BVAR(OCL_OUTPUT_LLVM_BEFORE_LINK, false);
  BVAR(OCL_OUTPUT_LLVM_AFTER_LINK, false);
  BVAR(OCL_OUTPUT_LLVM_AFTER_GEN, false);

  class gbeDiagnosticContext
  {
  public:
    gbeDiagnosticContext() : _str(""), messages(_str), printer(messages), _has_errors(false) {}
    void process(const llvm::DiagnosticInfo &diagnostic)
    {
      if (diagnostic.getSeverity() != DS_Remark) { // avoid noise from function inlining remarks
        diagnostic.print(printer);
      }
      if (diagnostic.getSeverity() == DS_Error) {
        _has_errors = true;
      }
    }
    std::string str(){return messages.str();}
    bool has_errors(){return _has_errors;}
  private:
    std::string _str;
    llvm::raw_string_ostream messages;
    llvm::DiagnosticPrinterRawOStream printer;
    bool _has_errors;
  };
  
  void gbeDiagnosticHandler(const llvm::DiagnosticInfo *diagnostic, void *context)
  {
    gbeDiagnosticContext *dc = reinterpret_cast<gbeDiagnosticContext*>(context);
    dc->process(*diagnostic);
  }

  bool llvmToGen(ir::Unit &unit, const void* module,
                 int optLevel, bool strictMath, int profiling, std::string &errors)
  {
    std::string errInfo;
    std::unique_ptr<llvm::raw_fd_ostream> o = NULL;
    if (OCL_OUTPUT_LLVM_BEFORE_LINK || OCL_OUTPUT_LLVM_AFTER_LINK || OCL_OUTPUT_LLVM_AFTER_GEN)
      o = std::unique_ptr<llvm::raw_fd_ostream>(new llvm::raw_fd_ostream(fileno(stdout), false));

    Module* cl_mod = NULL;
    if (module) {
      cl_mod = reinterpret_cast<Module*>(const_cast<void*>(module));
    }

    if (!cl_mod) return false;

    OUTPUT_BITCODE(BEFORE_LINK, (*cl_mod));
    //run ExpandConstantExprPass before collectDeviceEnqueueInfo
    //to simplify the analyze of block.
    PassRunner(*cl_mod).legacy({createExpandConstantExprPass()});
    /* Must call before materialize when link */
    collectDeviceEnqueueInfo(cl_mod, unit);

    std::unique_ptr<Module> M;

    /* Before do any thing, we first filter in all CL functions in bitcode. */
    /* Also set unit's pointer size in runBitCodeLinker */
    M.reset(runBitCodeLinker(cl_mod, strictMath, unit));

    if (M.get() == 0)
      return true;

    Module &mod = *M.get();
    gbeDiagnosticContext dc;
#if LLVM_VERSION_MAJOR >= 6
    mod.getContext().setDiagnosticHandlerCallBack(&gbeDiagnosticHandler,&dc);
#else
    mod.getContext().setDiagnosticHandler(&gbeDiagnosticHandler,&dc);
#endif

    OUTPUT_BITCODE(AFTER_LINK, mod);

    PassRunner passes(mod);
    runModulePass(passes, optLevel, strictMath);

    passes.legacy({createIntrinsicLoweringPass(),
                   createStripAttributesPass(true)}); // Strip unsupported attributes and calling conventions.
    passes.inlineAll();
    passes.opt("function(sroa<modify-cfg>)");
    passes.legacy({createLoadStoreOptimizationPass()});
    passes.opt(std::string("function(instsimplify,mem2reg") + (optLevel > 0 ? ",gvn)" : ")"));
    passes.legacy({createPrintfParserPass(unit),
                   createExpandConstantExprPass(),    // expand ConstantExpr
                   createLowerUnaryOpsPass(),         // fneg/freeze -> forms the backend knows
                   createSplitVectorCastsPass(),      // no vectors of integers over 64 bits
                   createScalarizePass(),             // Expand all vector ops
                   createExpandLargeIntegersPass(), // legalize large integer operation
                   createLowerInt64DivPass()});       // 64-bit / and % with float estimates
    // legalize will generate some silly instructions
    passes.opt(std::string("function(") + instcombine + ",instsimplify)");
    passes.legacy({createExpandConstantExprPass(),    // constant prop may generate ConstantExpr
                   createLowerUnaryOpsPass(),         // instcombine forms min/max/... of any width again
                   createSplitVectorCastsPass(),      // instcombine sees char3 as i24 again
                   createPromoteIntegersPass(),       // align integer size to power of two
                   createRemoveGEPPass(unit)});       // Constant prop may generate gep
    passes.opt("function(dce,simplifycfg,lower-switch)"); // simplify cfg will generate switch-case instruction
    if (profiling)
      passes.legacy({createProfilingInserterPass(profiling, unit)}); // insert the time stamp for profiling.
    passes.legacy({createLowerUnaryOpsPass(),         // fneg/freeze -> forms the backend knows
                   createSplitVectorCastsPass(),
                   createScalarizePass(),             // Expand all vector ops
                   createNarrowInt64MulPass()});
    if (OCL_OUTPUT_CFG) passes.opt("function(dot-cfg)");
    if (OCL_OUTPUT_CFG_ONLY) passes.opt("function(dot-cfg-only)");
    passes.legacy({createGenPass(unit)});
    errors = dc.str();
    if(dc.has_errors()){
      unit.setValid(false);
      return true;
    }

    // Print the code extra optimization passes
    OUTPUT_BITCODE(AFTER_GEN, mod);

    const ir::Unit::FunctionSet& fs = unit.getFunctionSet();
    ir::Unit::FunctionSet::const_iterator iter = fs.begin();
    while(iter != fs.end())
    {
      if (unit.getStructurize()) {
        ir::CFGStructurizer *structurizer = new ir::CFGStructurizer(iter->second);
        structurizer->StructurizeBlocks();
        delete structurizer;
      }
      if (OCL_OUTPUT_CFG_GEN_IR)
        iter->second->outputCFG();
      iter++;
    }

    return true;
  }
} /* namespace gbe */
