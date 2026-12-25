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

#include "llvm/Config/llvm-config.h"
#if LLVM_VERSION_MAJOR * 10 + LLVM_VERSION_MINOR >= 35
#include <set>

#include "llvm_includes.hpp"

#include "llvm/llvm_gen_backend.hpp"
#include "sys/map.hpp"


using namespace llvm;

namespace gbe {
    /* Decides which loops the following LoopUnroll pass must unroll: small ones
     * that access private memory, because private memory is slow on Gen and
     * unrolling often lets SROA turn it into registers. */
    struct CustomLoopUnroll : public PassInfoMixin<CustomLoopUnroll>
    {
      // Returns the value associated with the given metadata node name (for
      // example, "llvm.loop.unroll.count").  If no such named metadata node
      // exists, then nullptr is returned.
      static const MDNode *GetUnrollMetadataValue(const Loop *L,
                                                          StringRef Name) {
        MDNode *LoopID = L->getLoopID();
        if (!LoopID) return nullptr;
        // First operand should refer to the loop id itself.
        assert(LoopID->getNumOperands() > 0 && "requires at least one operand");
        assert(LoopID->getOperand(0) == LoopID && "invalid loop id");
        for (unsigned i = 1, e = LoopID->getNumOperands(); i < e; ++i) {
          const MDNode *MD = dyn_cast<MDNode>(LoopID->getOperand(i));
          if (!MD) continue;
          const MDString *S = dyn_cast<MDString>(MD->getOperand(0));
          if (!S) continue;
          if (Name == S->getString()) {
            return MD;
          }
        }
        return nullptr;
      }

      static unsigned GetUnrollCount(const Loop *L,
                                            StringRef Name) {
        const MDNode *MD = GetUnrollMetadataValue(L, "llvm.loop.unroll.count");
        if (MD) {
          assert(MD->getNumOperands() == 2 &&
                 "Unroll count hint metadata should have two operands.");
          unsigned Count;
          Count = mdconst::extract<ConstantInt>(MD->getOperand(1))->getZExtValue();
          assert(Count >= 1 && "Unroll count must be positive.");
          return Count;
        }
        return 0;
      }

      static void setUnrollHint(Loop *L, const char *hint) {
        LLVMContext &Context = L->getHeader()->getContext();
        MDNode *node = MDNode::get(Context, MDString::get(Context, hint));
        MDNode *NewLoopID = MDNode::getDistinct(Context, {nullptr, node});
        // operand 0 refers to the loop id itself
        NewLoopID->replaceOperandWith(0, NewLoopID);
        L->setLoopID(NewLoopID);
      }

      static bool hasPrivateLoadStore(Loop *L) {
        const std::vector<Loop*> subLoops = L->getSubLoops();
        std::set<BasicBlock*> subBlocks, blocks;

        for(auto l : subLoops)
          for(auto bb : l->getBlocks())
            subBlocks.insert(bb);
        for(auto bb : L->getBlocks())
          if (subBlocks.find(bb) == subBlocks.end())
            blocks.insert(bb);
        for(auto bb : blocks) {
          for (BasicBlock::iterator inst = bb->begin(), instE = bb->end(); inst != instE; ++inst) {
            unsigned addrSpace = -1;
            if (isa<LoadInst>(*inst)) {
              LoadInst *ld = cast<LoadInst>(&*inst);
              addrSpace = ld->getPointerAddressSpace();
            }
            else if (isa<StoreInst>(*inst)) {
              StoreInst *st = cast<StoreInst>(&*inst);
              addrSpace = st->getPointerAddressSpace();
            }
            if (addrSpace == 0)
              return true;
          }
        }
        return false;
      }
      static unsigned tripCount(ScalarEvolution &SE, Loop *L) {
        BasicBlock *exiting = L->getLoopLatch();
        if (!exiting || !L->isLoopExiting(exiting))
          exiting = L->getExitingBlock();
        return exiting ? SE.getSmallConstantTripCount(L, exiting) : 0;
      }

      // Loops with a large trip count of their own stay as they are. When a
      // loop and its parents together run more than 32 times, the parent at
      // which that happens is not unrolled:
      // for (int i = 0; i < 16; i++)      <- not unrolled
      //   for (int j = 0; j < 4; j++)
      //     for (int k = 0; k < 2; k++)
      static bool handleParentLoops(Loop *L, ScalarEvolution &SE) {
        unsigned count = tripCount(SE, L);
        if (count > 32)
          return false;
        for (Loop *parent = L->getParentLoop(); parent; parent = parent->getParentLoop()) {
          const unsigned parentCount = tripCount(SE, parent);
          if (parentCount != 0 && count * parentCount > 32) {
            if (!parent->getLoopID())
              setUnrollHint(parent, "llvm.loop.unroll.disable");
            break;
          }
          count *= parentCount;
        }
        return true;
      }

      PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
        LoopInfo &LI = AM.getResult<LoopAnalysis>(F);
        ScalarEvolution &SE = AM.getResult<ScalarEvolutionAnalysis>(F);
        bool changed = false;
        // inner loops first
        const auto loops = LI.getLoopsInPreorder();
        for (Loop *L : reverse(loops)) {
          if (GetUnrollMetadataValue(L, "llvm.loop.unroll.enable") ||
              GetUnrollMetadataValue(L, "llvm.loop.unroll.disable") ||
              GetUnrollCount(L, "llvm.loop.unroll.count") > 0)
            continue;
          if (!handleParentLoops(L, SE) || !hasPrivateLoadStore(L))
            continue;
          setUnrollHint(L, "llvm.loop.unroll.enable");
          changed = true;
        }
        (void)changed; // only loop metadata changes
        return PreservedAnalyses::all();
      }
    };

    void addCustomLoopUnrollPass(FunctionPassManager &FPM) {
      FPM.addPass(CustomLoopUnroll());
    }
} // end namespace
#endif
