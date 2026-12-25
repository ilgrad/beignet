/*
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
 * \file copy_coalescing.cpp
 *
 * Classic copy coalescing on classes of registers. Two classes interfere if a
 * member of one is written while a member of the other is alive and may hold a
 * different value. So all members of a class that are alive at the same point
 * always hold the same value.
 *
 * Liveness is the one of a single lane. Lanes that left a loop do not execute
 * the writes of the others, so their values survive in a shared register.
 */
#include "ir/copy_coalescing.hpp"
#include "ir/function.hpp"
#include "ir/liveness.hpp"
#include <algorithm>
#include <vector>

namespace gbe {
namespace ir {

  namespace {
    /*! One read or write of a register. Reads come before the write of the
     *  same instruction. */
    struct Access {
      uint32_t block, position;
      bool isDef;
      Instruction *insn;
      bool operator< (const Access &other) const {
        if (block != other.block) return block < other.block;
        if (position != other.position) return position < other.position;
        return isDef < other.isDef;
      }
    };

    struct Copy {
      Instruction *insn;
      int loopDepth;
    };

    class CopyCoalescing
    {
    public:
      CopyCoalescing(Function &fn) : fn(fn), liveness(fn) {}
      void run(void) {
        this->collect();
        // Copies in inner loops cost most, try them first
        std::stable_sort(copies.begin(), copies.end(), [](const Copy &a, const Copy &b) {
          return a.loopDepth > b.loopDepth;
        });
        for (const Copy &copy : copies) {
          const uint32_t dst = find(copy.insn->getDst(0).value());
          const uint32_t src = find(copy.insn->getSrc(0).value());
          if (dst != src && !this->interfere(dst, src) && !this->interfere(src, dst))
            this->merge(dst, src);
        }
        this->rewrite();
      }

    private:
      typedef std::vector<uint32_t> Members;

      void collect(void) {
        const uint32_t regNum = fn.regNum();
        accesses.resize(regNum);
        liveOut.resize(regNum);
        root.resize(regNum);
        members.resize(regNum);
        for (uint32_t reg = 0; reg < regNum; ++reg) {
          root[reg] = reg;
          members[reg].push_back(reg);
        }
        fn.foreachBlock([&](BasicBlock &bb) {
          const uint32_t block = blocks.size();
          const int depth = fn.getLoopDepth(bb.getLabelIndex());
          uint32_t position = 0;
          blocks.push_back(&bb);
          bb.foreach([&](Instruction &insn) {
            for (uint32_t i = 0; i < insn.getSrcNum(); ++i)
              accesses[insn.getSrc(i).value()].push_back({block, position, false, &insn});
            for (uint32_t i = 0; i < insn.getDstNum(); ++i)
              accesses[insn.getDst(i).value()].push_back({block, position, true, &insn});
            if (insn.getOpcode() == OP_MOV)
              copies.push_back({&insn, depth});
            position++;
          });
          for (Register reg : liveness.getLiveOut(&bb))
            if (reg.value() < regNum)
              liveOut[reg.value()].push_back(block);
        });
        for (auto &list : accesses)
          std::sort(list.begin(), list.end());
        copies.erase(std::remove_if(copies.begin(), copies.end(), [&](const Copy &copy) {
          const Register dst = copy.insn->getDst(0), src = copy.insn->getSrc(0);
          return !this->canShare(dst) || !this->canShare(src) ||
                 fn.getRegisterFamily(dst) != fn.getRegisterFamily(src);
        }), copies.end());
      }

      /*! Inputs have a fixed place, booleans may live in flag registers and
       *  immediates are folded into the instructions that use them. */
      bool canShare(Register reg) const {
        if (fn.isSpecialReg(reg) || fn.getArg(reg) != NULL || fn.isUniformRegister(reg) ||
            fn.getPushMap().find(reg) != fn.getPushMap().end() ||
            fn.getRegisterFamily(reg) == FAMILY_BOOL)
          return false;
        bool written = false;
        for (const Access &access : accesses[reg.value()])
          if (access.isDef) {
            if (access.insn->getOpcode() == OP_LOADI)
              return false;
            written = true;
          }
        return written;
      }

      uint32_t find(uint32_t reg) const {
        while (root[reg] != reg) reg = root[reg];
        return reg;
      }

      bool isLiveOut(uint32_t reg, uint32_t block) const {
        return std::binary_search(liveOut[reg].begin(), liveOut[reg].end(), block);
      }

      /*! Is the value of reg still read after this instruction (or reg written
       *  by the same instruction) */
      bool isLiveAfter(uint32_t reg, const Access &at) const {
        const std::vector<Access> &list = accesses[reg];
        auto next = std::lower_bound(list.begin(), list.end(), Access{at.block, at.position, true, NULL});
        if (next != list.end() && next->block == at.block)
          return next->position == at.position || !next->isDef;
        return this->isLiveOut(reg, at.block);
      }

      /*! Was reg last written before "at", in this block, as a copy of src? */
      bool isCopyOf(uint32_t reg, uint32_t src, const Access &at) const {
        const Access *last = this->lastWrite(reg, at);
        if (last == NULL || last->insn->getOpcode() != OP_MOV || last->insn->getSrc(0).value() != src)
          return false;
        const Access *change = this->lastWrite(src, at);
        return change == NULL || change->position < last->position;
      }

      const Access *lastWrite(uint32_t reg, const Access &at) const {
        const std::vector<Access> &list = accesses[reg];
        auto it = std::lower_bound(list.begin(), list.end(), Access{at.block, at.position, false, NULL});
        while (it != list.begin() && (--it)->block == at.block)
          if (it->isDef)
            return &*it;
        return NULL;
      }

      /*! Does a write to class a destroy a value of class b? */
      bool interfere(uint32_t a, uint32_t b) const {
        for (uint32_t reg : members[a])
          for (const Access &access : accesses[reg]) {
            if (!access.isDef)
              continue;
            const bool isCopy = access.insn->getOpcode() == OP_MOV;
            const uint32_t src = isCopy ? access.insn->getSrc(0).value() : 0;
            if (isCopy && find(src) == b)
              continue;
            for (uint32_t other : members[b])
              if (this->isLiveAfter(other, access) && !(isCopy && this->isCopyOf(other, src, access)))
                return true;
          }
        return false;
      }

      void merge(uint32_t a, uint32_t b) {
        if (members[a].size() < members[b].size())
          std::swap(a, b);
        root[b] = a;
        members[a].insert(members[a].end(), members[b].begin(), members[b].end());
        members[b].clear();
      }

      void rewrite(void) {
        for (uint32_t block = 0; block < blocks.size(); ++block) {
          BasicBlock &bb = *blocks[block];
          bb.foreach([&](Instruction &insn) {
            for (uint32_t i = 0; i < insn.getSrcNum(); ++i) {
              const uint32_t reg = insn.getSrc(i).value();
              if (find(reg) != reg)
                insn.setSrc(i, Register(find(reg)));
            }
            for (uint32_t i = 0; i < insn.getDstNum(); ++i) {
              const uint32_t reg = insn.getDst(i).value();
              if (find(reg) != reg)
                insn.setDst(i, Register(find(reg)));
              // Written in several places, so it is not uniform, even if all
              // sources of this instruction are.
              if (members[find(reg)].size() > 1)
                bb.definedPhiRegs.insert(Register(find(reg)));
            }
            if (insn.getOpcode() == OP_MOV && insn.getDst(0) == insn.getSrc(0))
              insn.remove();
          });
          // The value of a PHI may be undefined here, but the same register
          // may hold another one that is not.
          set<Register> undefined;
          for (Register reg : bb.undefPhiRegs) {
            const uint32_t r = find(reg.value());
            bool alive = false;
            for (uint32_t other : members[r])
              alive = alive || this->isLiveOut(other, block);
            if (!alive)
              undefined.insert(Register(r));
          }
          bb.undefPhiRegs.clear();
          for (Register reg : undefined)
            bb.undefPhiRegs.insert(reg);
        }
      }

      Function &fn;
      Liveness liveness;
      std::vector<BasicBlock *> blocks;
      std::vector<Copy> copies;
      std::vector<std::vector<Access>> accesses; //!< of each register, in program order
      std::vector<std::vector<uint32_t>> liveOut; //!< blocks each register outlives
      std::vector<uint32_t> root;                //!< parent in its class
      std::vector<Members> members;              //!< of each class, at its root
    };
  } /* anonymous namespace */

  void coalesceCopies(Function &fn) {
    CopyCoalescing(fn).run();
  }

} /* namespace ir */
} /* namespace gbe */
