
#include <memory>
#include "backend/gen_insn_selection.hpp"
#include "backend/gen_context.hpp"
#include "ir/function.hpp"
#include "ir/liveness.hpp"
#include "ir/profile.hpp"
#include "sys/cvar.hpp"
#include <algorithm>
#include <climits>
#include <map>
#include <math.h>

namespace gbe {
//helper functions
static uint32_t CalculateElements(const GenRegister &reg, uint32_t execWidth) {
  uint32_t elements = 0;
  uint32_t elementSize = typeSize(reg.type);
  uint32_t width = GenRegister::width_size(reg);
  // reg may be other insn's source, this insn's width don't force large then execWidth.
  //assert(execWidth >= width);
  uint32_t height = execWidth / width;
  uint32_t vstride = GenRegister::vstride_size(reg);
  uint32_t hstride = GenRegister::hstride_size(reg);
  uint32_t base = reg.nr * GEN_REG_SIZE + reg.subnr;
  for (uint32_t i = 0; i < height; ++i) {
    uint32_t offsetInByte = base;
    for (uint32_t j = 0; j < width; ++j) {
      uint32_t offsetInType = offsetInByte / elementSize;
      //it is possible that offsetInType > 32, it doesn't matter even elements is 32 bit.
      //the reseason is that if one instruction span several registers,
      //the other registers' visit pattern is same as first register if the vstride is normal(width * hstride)
      assert(vstride == width * hstride);
      elements |= (1 << offsetInType);
      offsetInByte += hstride * elementSize;
    }
    base += vstride * elementSize;
  }
  return elements;
}

class ReplaceInfo {
public:
  ReplaceInfo(SelectionInstruction &insn, const GenRegister &intermedia, const GenRegister &replacement)
      : insn(insn), intermedia(intermedia), replacement(replacement) {
    assert(insn.opcode == SEL_OP_MOV || insn.opcode == SEL_OP_ADD);
    assert(&(insn.dst(0)) == &intermedia);
    this->elements = CalculateElements(intermedia, insn.state.execWidth);
    replacementOverwritten = false;
  }

  SelectionInstruction &insn;
  const GenRegister &intermedia;
  uint32_t elements;
  const GenRegister &replacement;
  set<GenRegister *> toBeReplaceds;
  set<SelectionInstruction *> toBeReplacedInsns;
  bool replacementOverwritten;
};

class SelOptimizer {
public:
  explicit SelOptimizer(const GenContext &ctx) : ctx(ctx) {}
  virtual void run() = 0;
  virtual ~SelOptimizer() {}

protected:
  const GenContext &ctx; //in case that we need it
};

class SelBasicBlockOptimizer : public SelOptimizer {
public:
  SelBasicBlockOptimizer(const GenContext &ctx, const ir::Liveness::LiveOut &liveout, SelectionBlock &bb)
      : SelOptimizer(ctx), bb(bb), liveout(liveout), optimized(false) {}
  ~SelBasicBlockOptimizer() {}
  virtual void run();

private:
  // local copy propagation

  typedef map<ir::Register, std::unique_ptr<ReplaceInfo>> ReplaceInfoMap;
  ReplaceInfoMap replaceInfoMap;
  void doLocalCopyPropagation();
  void addToReplaceInfoMap(SelectionInstruction &insn);
  void changeInsideReplaceInfoMap(const SelectionInstruction &insn, GenRegister &var);
  void removeFromReplaceInfoMap(const SelectionInstruction &insn, const GenRegister &var);
  void doReplacement(ReplaceInfo *info);
  bool CanBeReplaced(const ReplaceInfo *info, const SelectionInstruction &insn, const GenRegister &var);
  void cleanReplaceInfoMap();
  void doZeroAddedOptimization(SelectionInstruction &insn);

  SelectionBlock &bb;
  const ir::Liveness::LiveOut &liveout;
  bool optimized;
  static const size_t MaxTries = 1; //the max times of optimization try
};

/*! A copy of the 32 bits of a load that are the same for all lanes: every type may read them */
static bool isCopyOfBits(const ReplaceInfo *info) {
  const GenRegister &from = info->replacement;
  return info->insn.opcode == SEL_OP_MOV && info->insn.state.execWidth == 1 && from.type == GEN_TYPE_UD &&
         !from.negation && !from.absolute;
}

void SelBasicBlockOptimizer::doReplacement(ReplaceInfo *info) {
  for (GenRegister *reg : info->toBeReplaceds) {
    const uint32_t type = reg->type;
    GenRegister::propagateRegister(*reg, info->replacement);
    reg->type = type;
  }
  bb.insnList.erase(&(info->insn));
  optimized = true;
}

void SelBasicBlockOptimizer::cleanReplaceInfoMap() {
  for (auto &pair : replaceInfoMap) doReplacement(pair.second.get());
  replaceInfoMap.clear();
}

void SelBasicBlockOptimizer::removeFromReplaceInfoMap(const SelectionInstruction &insn, const GenRegister &var) {
  for (ReplaceInfoMap::iterator pos = replaceInfoMap.begin(); pos != replaceInfoMap.end(); ++pos) {
    ReplaceInfo *info = pos->second.get();
    if (info->intermedia.reg() == var.reg()) { //intermedia is overwritten
      if (info->intermedia.quarter == var.quarter && info->intermedia.subnr == var.subnr &&
          info->intermedia.nr == var.nr) {
        // We need to check the if intermedia is fully overwritten, they may be in some prediction state.
        if (CanBeReplaced(info, insn, var)) doReplacement(info);
      }
      replaceInfoMap.erase(pos);
      return;
    }
    if (info->replacement.reg() == var.reg()) { //replacement is overwritten
      //there could be more than one replacements (with different physical subnr) overwritten,
      //so do not break here, need to scann the whole map.
      //here is an example:
      // mov %10, %9.0
      // mov %11, %9.1
      // ...
      // mov %9, %8
      //both %9.0 and %9.1 are collected into replacement in the ReplaceInfoMap after the first two insts are scanned.
      //when scan the last inst that %9 is overwritten, we should flag both %9.0 and %9.1 in the map.
      info->replacementOverwritten = true;
    }
  }
}

void SelBasicBlockOptimizer::addToReplaceInfoMap(SelectionInstruction &insn) {
  assert(insn.opcode == SEL_OP_MOV || insn.opcode == SEL_OP_ADD);
  const GenRegister &src =
      insn.opcode == SEL_OP_ADD && insn.src(0).file == GEN_IMMEDIATE_VALUE ? insn.src(1) : insn.src(0);

  // The limits of the saturation change the value.
  if (insn.state.saturate) return;

  // This also sets a flag register, which branches and selects refer to
  // without naming it as a source. A predicated copy is only a partial one.
  if (insn.state.modFlag || insn.state.predicate != GEN_PREDICATE_NONE) return;

  const GenRegister &dst = insn.dst(0);
  if (src.type != dst.type || src.file != dst.file) return;

  if (src.hstride != GEN_HORIZONTAL_STRIDE_0 && src.hstride != dst.hstride) return;

  if (liveout.find(dst.reg()) != liveout.end()) return;

  replaceInfoMap[dst.reg()] = std::make_unique<ReplaceInfo>(insn, dst, src);
}

bool SelBasicBlockOptimizer::CanBeReplaced(const ReplaceInfo *info, const SelectionInstruction &insn,
                                           const GenRegister &var) {
  //some conditions here are very strict, while some conditions are very light
  //the reason is that i'm unable to find a perfect condition now in the first version
  //need to refine the conditions when debugging/optimizing real kernels

  if (insn.opcode == SEL_OP_BSWAP) //should remove once bswap issue is fixed
    return false;

  //the src modifier is not supported by the following instructions
  if (info->replacement.negation || info->replacement.absolute) {
    switch (insn.opcode) {
    case SEL_OP_MATH: {
      switch (insn.extra.function) {
      case GEN_MATH_FUNCTION_INT_DIV_QUOTIENT:
      case GEN_MATH_FUNCTION_INT_DIV_REMAINDER:
      case GEN_MATH_FUNCTION_INT_DIV_QUOTIENT_AND_REMAINDER: return false;
      default: break;
      }

      break;
    }
    case SEL_OP_CBIT:
    case SEL_OP_BFREV:
    case SEL_OP_LZD:
    case SEL_OP_HADD:
    case SEL_OP_RHADD: return false;
    default: break;
    }
  }

  // The EU computes "-x" and "(abs)x" with one more bit, so -INT_MIN is
  // +2147483648 there and not INT_MIN again. That is only the same thing
  // where nothing but the low bits of the result count.
  const uint32_t type = info->replacement.type;
  if ((info->replacement.negation || info->replacement.absolute) && type != GEN_TYPE_F) {
    if (insn.state.saturate || insn.state.modFlag || insn.dstNum == 0 || insn.dst(0).file != GEN_GENERAL_REGISTER_FILE)
      return false;
    switch (insn.opcode) {
    case SEL_OP_MOV:
    case SEL_OP_ADD:
    case SEL_OP_MUL:
    case SEL_OP_SHL:
    case SEL_OP_AND:
    case SEL_OP_OR:
    case SEL_OP_XOR:
    case SEL_OP_SEL: {
      const uint32_t to = insn.dst(0).type;
      if (to == GEN_TYPE_F || typeSize(to) > typeSize(type)) return false;
      break;
    }
    default: return false;
    }
  }

  if (insn.isWrite() || insn.isRead()) //register in selection vector
    return false;

  if (info->replacementOverwritten) return false;

  if (info->insn.state.noMask == 0 && insn.state.noMask == 1) return false;

  // If insn is in no prediction state, it will overwrite the info insn.
  if (info->insn.state.predicate != insn.state.predicate && insn.state.predicate != GEN_PREDICATE_NONE) return false;

  if (info->insn.state.inversePredicate != insn.state.inversePredicate) return false;

  if ((info->intermedia.type == var.type || (isCopyOfBits(info) && typeSize(var.type) == 4)) &&
      info->intermedia.quarter == var.quarter && info->intermedia.subnr == var.subnr && info->intermedia.nr == var.nr) {
    uint32_t elements = CalculateElements(var, insn.state.execWidth); //considering width, hstrid, vstrid and execWidth
    if (info->elements == elements) return true;
  }

  return false;
}

void SelBasicBlockOptimizer::changeInsideReplaceInfoMap(const SelectionInstruction &insn, GenRegister &var) {
  if (var.file != GEN_GENERAL_REGISTER_FILE) return; // the number of an immediate is no register
  ReplaceInfoMap::iterator it = replaceInfoMap.find(var.reg());
  if (it != replaceInfoMap.end()) { //same ir register
    ReplaceInfo *info = it->second.get();
    if (CanBeReplaced(info, insn, var)) {
      info->toBeReplaceds.insert(&var);
    } else {
      //if it is the same ir register, but could not be replaced for some reason,
      //that means we could not remove MOV instruction, and so no replacement,
      //so we'll remove the info for this case.
      replaceInfoMap.erase(it);
    }
  }
}

void SelBasicBlockOptimizer::doLocalCopyPropagation() {
  for (SelectionInstruction &insn : bb.insnList) {
    for (uint8_t i = 0; i < insn.srcNum; ++i) changeInsideReplaceInfoMap(insn, insn.src(i));

    for (uint8_t i = 0; i < insn.dstNum; ++i) removeFromReplaceInfoMap(insn, insn.dst(i));

    if (insn.opcode == SEL_OP_MOV) addToReplaceInfoMap(insn);

    doZeroAddedOptimization(insn);
  }
  cleanReplaceInfoMap();
}

/* LLVM transform Mad(a, -b, c) to
     Add b, -b, 0
     Mad val, a, b, c
     for Gen support negtive modifier, mad(a, -b, c) is native suppoted.
     Also it can be used for the same like instruction sequence.
     Do it just like a:  mov b, -b, so it is a Mov operation like LocalCopyPropagation
  */
void SelBasicBlockOptimizer::doZeroAddedOptimization(SelectionInstruction &insn) {
  if (insn.opcode == SEL_OP_ADD) {
    GenRegister src0 = insn.src(0);
    GenRegister src1 = insn.src(1);
    // 0x80000000 is -0.0f, the neutral element for floats: x + 0.0f is not x
    // when x is -0.0f.
    auto isZero = [](const GenRegister &imm) {
      if (imm.file != GEN_IMMEDIATE_VALUE) return false;
      if (imm.type == GEN_TYPE_F) return imm.value.ud == 0x80000000u;
      if (imm.type == GEN_TYPE_UD || imm.type == GEN_TYPE_D) return imm.value.ud == 0;
      return false;
    };
    if (isZero(src0) || isZero(src1)) addToReplaceInfoMap(insn);
  }
}

void SelBasicBlockOptimizer::run() {
  for (size_t i = 0; i < MaxTries; ++i) {
    optimized = false;

    doLocalCopyPropagation();
    //doOtherLocalOptimization();

    if (!optimized) break; //break since no optimization found at this round
  }
}

class SelGlobalOptimizer : public SelOptimizer {
public:
  explicit SelGlobalOptimizer(const GenContext &ctx) : SelOptimizer(ctx) {}
  ~SelGlobalOptimizer() {}
  virtual void run();
};

class SelGlobalImmMovOpt : public SelGlobalOptimizer {
public:
  SelGlobalImmMovOpt(const GenContext &ctx, intrusive_list<SelectionBlock> *blockList) : SelGlobalOptimizer(ctx) {
    mblockList = blockList;
  }

  virtual void run();

  void addToReplaceInfoMap(SelectionInstruction &insn);
  void doGlobalCopyPropagation();
  bool CanBeReplaced(const ReplaceInfo *info, SelectionInstruction &insn, const GenRegister &var);
  void cleanReplaceInfoMap();
  void doReplacement(ReplaceInfo *info);

private:
  intrusive_list<SelectionBlock> *mblockList;

  typedef map<ir::Register, std::unique_ptr<ReplaceInfo>> ReplaceInfoMap;
  ReplaceInfoMap replaceInfoMap;
};

extern void outputSelectionInst(SelectionInstruction &insn);

void SelGlobalImmMovOpt::cleanReplaceInfoMap() {
  for (auto &pair : replaceInfoMap) doReplacement(pair.second.get());
  replaceInfoMap.clear();
}

/*! The number of an immediate with its modifiers */
template <typename T> static T immediateValue(const GenRegister &reg, T value) {
  if (reg.absolute && value < T(0)) value = T(0) - value;
  if (reg.negation) value = T(0) - value;
  return value;
}

template <typename T> static T fold(uint32_t opcode, T a, T b) {
  if (opcode == SEL_OP_ADD) return a + b;
  if (opcode == SEL_OP_MUL) return a * b;
  if constexpr (std::is_integral_v<T>) {
    if (opcode == SEL_OP_AND) return a & b;
    if (opcode == SEL_OP_OR) return a | b;
    if (opcode == SEL_OP_XOR) return a ^ b;
  }
  NOT_SUPPORTED;
  return a;
}

void SelGlobalImmMovOpt::doReplacement(ReplaceInfo *info) {
  for (GenRegister *reg : info->toBeReplaceds) {
    GenRegister::propagateRegister(*reg, info->replacement);
  }

  //after imm opt, maybe both src are imm, convert it to mov
  for (SelectionInstruction *insn : info->toBeReplacedInsns) {
    GenRegister &src0 = insn->src(0);
    GenRegister &src1 = insn->src(1);
    if (src0.file == GEN_IMMEDIATE_VALUE) {
      if (src1.file == GEN_IMMEDIATE_VALUE) {
        if (src0.type == GEN_TYPE_F)
          insn->src(0) = GenRegister::immf(
              fold(insn->opcode, immediateValue(src0, src0.value.f), immediateValue(src1, src1.value.f)));
        else {
          // unsigned arithmetic wraps around like the GPU
          auto value = [](const GenRegister &reg) {
            GBE_ASSERT(reg.type == GEN_TYPE_D || reg.type == GEN_TYPE_UD);
            return reg.type == GEN_TYPE_D ? uint32_t(immediateValue(reg, int64_t(reg.value.d)))
                                          : immediateValue(reg, reg.value.ud);
          };
          const uint32_t result = fold(insn->opcode, value(src0), value(src1));
          insn->src(0) = src0.type == GEN_TYPE_D && src1.type == GEN_TYPE_D ? GenRegister::immd(result)
                                                                            : GenRegister::immud(result);
        }
        insn->opcode = SEL_OP_MOV;
        insn->srcNum = 1;
      } else {
        //src0 cant be immediate, so exchange with src1
        std::swap(src0, src1);
      }
    }
  }

  info->insn.parent->insnList.erase(&(info->insn));
}

void SelGlobalImmMovOpt::addToReplaceInfoMap(SelectionInstruction &insn) {
  assert(insn.opcode == SEL_OP_MOV);
  const GenRegister &src = insn.src(0);
  const GenRegister &dst = insn.dst(0);
  if (src.type != dst.type) return;

  replaceInfoMap[dst.reg()] = std::make_unique<ReplaceInfo>(insn, dst, src);
}

bool SelGlobalImmMovOpt::CanBeReplaced(const ReplaceInfo *info, SelectionInstruction &insn, const GenRegister &var) {
  // immediates have no source modifiers, "-reg" would become "+value"
  if (var.negation || var.absolute) return false;

  // Folding two immediates knows nothing about saturation.
  if (insn.state.saturate) return false;

  switch (insn.opcode) {
  // imm source is supported by these instructions. And
  // the src operators can be exchange in these instructions
  case SEL_OP_ADD:
  case SEL_OP_MUL:
  case SEL_OP_AND:
  case SEL_OP_OR:
  case SEL_OP_XOR: break;
  default: return false;
  }

  if (info->intermedia.type != var.type) {
    assert(info->replacement.file == GEN_IMMEDIATE_VALUE);
    if (!((var.type == GEN_TYPE_D && info->intermedia.type == GEN_TYPE_UD) ||
          (var.type == GEN_TYPE_UD && info->intermedia.type == GEN_TYPE_D))) {
      return false;
    }
  }

  if (info->intermedia.quarter == var.quarter && info->intermedia.subnr == var.subnr && info->intermedia.nr == var.nr) {
    uint32_t elements = CalculateElements(var, insn.state.execWidth); //considering width, hstrid, vstrid and execWidth
    if (info->elements != elements) return false;
  }

  return true;
}

void SelGlobalImmMovOpt::doGlobalCopyPropagation() {
  for (SelectionBlock &block : *mblockList) {
    for (SelectionInstruction &insn : block.insnList) {
      for (uint8_t i = 0; i < insn.srcNum; ++i) {
        if (insn.src(i).file != GEN_GENERAL_REGISTER_FILE) continue;
        ReplaceInfoMap::iterator it = replaceInfoMap.find(insn.src(i).reg());
        if (it != replaceInfoMap.end()) {
          ReplaceInfo *info = it->second.get();
          if (CanBeReplaced(info, insn, insn.src(i))) {
            info->toBeReplaceds.insert(&insn.src(i));
            info->toBeReplacedInsns.insert(&insn);
          } else {
            replaceInfoMap.erase(it);
          }
        }
      }

      for (uint8_t i = 0; i < insn.dstNum; ++i) {
        ReplaceInfoMap::iterator it = replaceInfoMap.find(insn.dst(i).reg());
        if (it != replaceInfoMap.end()) {
          ReplaceInfo *info = it->second.get();
          if (&(info->insn) != &insn) {
            replaceInfoMap.erase(it);
          }
        }
      }
    }

    if (replaceInfoMap.empty()) break;
  }

  cleanReplaceInfoMap();
}

void SelGlobalImmMovOpt::run() {
  bool canbeOpt = false;

  /*global immediates are set in entry block, the following is example of GEN IR

          decl_input.global %41 dst
            ## 0 output register ##
            ## 0 pushed register
            ## 3 blocks ##
          LABEL $0
            LOADI.uint32 %42 0
            LOADI.uint32 %43 48

          LABEL $1
            MUL.int32 %44 %3   %12
            ADD.int32 %49 %42 %48
            ...
    */
  SelectionBlock &block = *mblockList->begin();
  for (SelectionInstruction &insn : block.insnList) {
    if (insn.opcode != SEL_OP_MOV) // e.g. a label has no source
      continue;
    const GenRegister &src0 = insn.src(0);
    if (src0.file == GEN_IMMEDIATE_VALUE &&
        (src0.type == GEN_TYPE_UD || src0.type == GEN_TYPE_D || src0.type == GEN_TYPE_F)) {
      addToReplaceInfoMap(insn);
      canbeOpt = true;
    }
  }

  if (!canbeOpt) return;

  doGlobalCopyPropagation();
}

void SelGlobalOptimizer::run() {}

/* A calculation with double packs its operands and unpacks its result, see
 * GenContext::emitDoubleInstruction. If the next one in the block needs the same
 * value, it takes the packed register as it is. An unpacked value that nobody
 * reads then is not written at all. */
class SelDoublePackOpt : public SelOptimizer {
public:
  SelDoublePackOpt(const GenContext &ctx, const ir::Liveness::LiveOut &liveout, SelectionBlock &bb)
      : SelOptimizer(ctx), bb(bb), liveout(liveout) {}
  virtual void run();

private:
  struct Packed {
    GenRegister reg;
    uint32_t execWidth; //!< 1: only the first four channels are there
  };
  void reusePacked();
  void removeUnused();
  SelectionBlock &bb;
  const ir::Liveness::LiveOut &liveout;
};

void SelDoublePackOpt::run() {
  reusePacked();
  removeUnused();
}

void SelDoublePackOpt::reusePacked() {
  map<ir::Register, Packed> packedOf;          // 64-bit register -> the same value packed
  map<ir::Register, GenRegister> replacements; // packed register -> another one with the same value
  for (auto it = bb.insnList.begin(); it != bb.insnList.end();) {
    SelectionInstruction &insn = *it++;
    if (insn.opcode == SEL_OP_DOUBLE_PACK) {
      const auto known = packedOf.find(insn.src(0).reg());
      if (known != packedOf.end() && known->second.execWidth >= insn.state.execWidth) {
        replacements[insn.dst(0).reg()] = known->second.reg;
        bb.insnList.erase(&insn);
      } else
        packedOf[insn.src(0).reg()] = {insn.dst(0), insn.state.execWidth};
      continue;
    }
    if (insn.isDouble() && insn.opcode != SEL_OP_DOUBLE_FROM32) {
      for (uint32_t i = 0; i < insn.srcNum; ++i)
        for (auto other = replacements.find(insn.src(i).reg()); other != replacements.end();
             other = replacements.find(insn.src(i).reg())) {
          const bool modified = other->second.negation || other->second.absolute;
          if (modified && insn.opcode == SEL_OP_DOUBLE_UNPACK) break;
          GenRegister &src = insn.src(i);
          src.value.reg = other->second.reg();
          if (!src.absolute) {
            src.negation ^= other->second.negation;
            src.absolute = other->second.absolute;
          }
        }
      // -x and |x| cost nothing as an operand
      if (insn.opcode == SEL_OP_DOUBLE_MOV) replacements[insn.dst(0).reg()] = insn.src(0);
    }
    for (uint32_t i = 0; i < insn.dstNum; ++i)
      if (insn.dst(i).file == GEN_GENERAL_REGISTER_FILE && !insn.dst(i).physical) packedOf.erase(insn.dst(i).reg());
    if (insn.opcode == SEL_OP_DOUBLE_UNPACK) packedOf[insn.dst(0).reg()] = {insn.src(0), insn.state.execWidth};
  }
}

void SelDoublePackOpt::removeUnused() {
  set<ir::Register> read;
  vector<SelectionInstruction *> unused;
  for (auto it = bb.insnList.rbegin(); it != bb.insnList.rend(); --it) {
    SelectionInstruction &insn = *it;
    if (insn.isDouble()) {
      const ir::Register reg = insn.dst(0).reg();
      if (!read.contains(reg) && !liveout.contains(reg)) {
        unused.push_back(&insn);
        continue;
      }
    }
    for (uint32_t i = 0; i < insn.srcNum; ++i)
      if (insn.src(i).file == GEN_GENERAL_REGISTER_FILE && !insn.src(i).physical) read.insert(insn.src(i).reg());
  }
  for (SelectionInstruction *insn : unused) bb.insnList.erase(insn);
}

/* Bytes and words of a 32-bit value are used where they are, without a copy into a register of their own:
 *
 *   UNPACK_BYTE a, b, c, d <- x              MOV y:F <- x.1<32,8,4>:UB
 *   MOV y:F <- b                      ==>
 *
 * PACK_BYTE converts its first two sources itself. The hardware can not write the results of a conversion to the
 * other two bytes. */
class SelBytePackOpt : public SelOptimizer {
public:
  SelBytePackOpt(const GenContext &ctx, const ir::Liveness::LiveOut &liveout, SelectionBlock &bb)
      : SelOptimizer(ctx), bb(bb), liveout(liveout) {}
  virtual void run();

private:
  /*! The same value in another register */
  struct Value {
    GenRegister dst, src;
    GenInstructionState state;
  };
  typedef map<ir::Register, Value> Values;
  static bool isWholeRegister(const GenRegister &reg) {
    return reg.file == GEN_GENERAL_REGISTER_FILE && !reg.physical && !reg.subphysical && !reg.quarter &&
           !reg.negation && !reg.absolute && reg.address_mode == GEN_ADDRESS_DIRECT;
  }
  static const Value *find(const Values &values, const SelectionInstruction &insn, const GenRegister &reg);
  static void forget(Values &values, ir::Register reg);
  void add(const SelectionInstruction &insn, const GenRegister &dst, const GenRegister &src);
  void replace(const SelectionInstruction &insn, GenRegister &reg);
  void convertInPack(SelectionInstruction &insn);
  void removeUnused();
  SelectionBlock &bb;
  const ir::Liveness::LiveOut &liveout;
  Values parts;     //!< copies of bytes and words
  Values converted; //!< 32-bit registers with a converted value in their lowest bytes
  set<ir::Register> replaced;
};

const SelBytePackOpt::Value *SelBytePackOpt::find(const Values &values, const SelectionInstruction &insn,
                                                  const GenRegister &reg) {
  if (reg.file != GEN_GENERAL_REGISTER_FILE || reg.physical) return nullptr;
  const auto it = values.find(reg.reg());
  if (it == values.end()) return nullptr;
  const GenInstructionState &state = it->second.state;
  if (state.execWidth != insn.state.execWidth || state.quarterControl != insn.state.quarterControl) return nullptr;
  if (insn.state.noMask && !state.noMask) return nullptr; // reads lanes that were not written
  return &it->second;
}

void SelBytePackOpt::forget(Values &values, ir::Register reg) {
  for (auto it = values.begin(); it != values.end();)
    if (it->second.dst.reg() == reg || it->second.src.reg() == reg)
      it = values.erase(it);
    else
      ++it;
}

void SelBytePackOpt::add(const SelectionInstruction &insn, const GenRegister &dst, const GenRegister &src) {
  if (!isWholeRegister(dst) || src.file != GEN_GENERAL_REGISTER_FILE || src.physical || src.quarter || src.negation ||
      src.absolute || src.reg() == dst.reg() || insn.state.predicate != GEN_PREDICATE_NONE || insn.state.modFlag)
    return;
  const uint32_t size = typeSize(dst.type);
  if (size < 4 && size == typeSize(src.type) && (dst.type == src.type || !insn.state.saturate))
    parts[dst.reg()] = {dst, src, insn.state};
  else if (dst.type == GEN_TYPE_UB && dst.hstride == GEN_HORIZONTAL_STRIDE_4 && src.type == GEN_TYPE_F &&
           isWholeRegister(src))
    converted[dst.reg()] = {dst, src, insn.state};
}

void SelBytePackOpt::replace(const SelectionInstruction &insn, GenRegister &reg) {
  const Value *value = find(parts, insn, reg);
  if (!value || reg.subphysical || reg.quarter || reg.hstride != value->dst.hstride ||
      typeSize(reg.type) != typeSize(value->dst.type))
    return;
  GenRegister part = value->src;
  part.type = reg.type;
  part.negation = reg.negation;
  part.absolute = reg.absolute;
  replaced.insert(reg.reg());
  reg = part;
}

void SelBytePackOpt::convertInPack(SelectionInstruction &insn) {
  if (insn.extra.elem != 4 || insn.state.saturate) return;
  const Value *values[2] = {};
  for (uint32_t i = 0; i < 2 && i < insn.srcNum; ++i) {
    const GenRegister &src = insn.src(i);
    if (src.subphysical && src.nr * GEN_REG_SIZE + src.subnr != 0) continue;
    if (src.type == GEN_TYPE_UB && src.hstride == GEN_HORIZONTAL_STRIDE_4) values[i] = find(converted, insn, src);
  }
  // One flag for all sources. It does not change those that are bytes already.
  if (values[0] && values[1] && values[0]->state.saturate != values[1]->state.saturate) values[1] = nullptr;
  for (uint32_t i = 0; i < 2; ++i)
    if (values[i]) {
      replaced.insert(insn.src(i).reg());
      insn.src(i) = values[i]->src;
      insn.state.saturate = values[i]->state.saturate;
    }
}

void SelBytePackOpt::run() {
  for (SelectionInstruction &insn : bb.insnList) {
    switch (insn.opcode) {
    case SEL_OP_MOV:
      if (typeSize(insn.dst(0).type) <= 4) replace(insn, insn.src(0));
      break;
    case SEL_OP_PACK_BYTE:
      for (uint32_t i = 0; i < insn.srcNum; ++i) replace(insn, insn.src(i));
      convertInPack(insn);
      break;
    case SEL_OP_LABEL: // other lanes are active after these
    case SEL_OP_ELSE:
    case SEL_OP_ENDIF:
      parts.clear();
      converted.clear();
      break;
    default: break;
    }
    for (uint32_t i = 0; i < insn.dstNum; ++i)
      if (insn.dst(i).file == GEN_GENERAL_REGISTER_FILE && !insn.dst(i).physical) {
        forget(parts, insn.dst(i).reg());
        forget(converted, insn.dst(i).reg());
      }
    if (insn.opcode == SEL_OP_MOV) add(insn, insn.dst(0), insn.src(0));
    if (insn.opcode == SEL_OP_UNPACK_BYTE)
      for (uint32_t i = 0; i < insn.dstNum; ++i) {
        GenRegister part = GenRegister::splitReg(insn.src(0), insn.extra.elem, i);
        part.subphysical = 1;
        add(insn, insn.dst(i), part);
      }
  }
  removeUnused();
}

void SelBytePackOpt::removeUnused() {
  set<ir::Register> read;
  vector<SelectionInstruction *> unused;
  for (auto it = bb.insnList.rbegin(); it != bb.insnList.rend(); --it) {
    SelectionInstruction &insn = *it;
    if (insn.opcode == SEL_OP_MOV || insn.opcode == SEL_OP_UNPACK_BYTE) {
      bool used = false, wasReplaced = false;
      for (uint32_t i = 0; i < insn.dstNum; ++i) {
        const GenRegister &dst = insn.dst(i);
        if (dst.file != GEN_GENERAL_REGISTER_FILE || dst.physical) {
          used = true;
          continue;
        }
        used |= read.contains(dst.reg()) || liveout.contains(dst.reg());
        wasReplaced |= replaced.contains(dst.reg());
      }
      used |= !wasReplaced || insn.state.modFlag;
      if (!used) {
        unused.push_back(&insn);
        continue;
      }
    }
    for (uint32_t i = 0; i < insn.srcNum; ++i)
      if (insn.src(i).file == GEN_GENERAL_REGISTER_FILE && !insn.src(i).physical) read.insert(insn.src(i).reg());
  }
  for (SelectionInstruction *insn : unused) bb.insnList.erase(insn);
}

BVAR(OCL_GLOBAL_IMM_OPTIMIZATION, true);
BVAR(OCL_OPTIMIZE_DOUBLE_PACK, true);
BVAR(OCL_OPTIMIZE_BYTE_PACK, true);

void Selection::optimize() {
  //do global imm opt first to make more local opt
  if (OCL_GLOBAL_IMM_OPTIMIZATION) {
    SelGlobalImmMovOpt gopt(getCtx(), blockList);
    gopt.run();
  }

  //do basic block level optimization
  for (SelectionBlock &block : *blockList) {
    SelBasicBlockOptimizer bbopt(getCtx(), getCtx().getLiveOut(block.bb), block);
    bbopt.run();
    if (OCL_OPTIMIZE_DOUBLE_PACK) SelDoublePackOpt(getCtx(), getCtx().getLiveOut(block.bb), block).run();
    if (OCL_OPTIMIZE_BYTE_PACK) SelBytePackOpt(getCtx(), getCtx().getLiveOut(block.bb), block).run();
  }

  //do global optimization
}

void Selection::addID() {
  uint32_t insnID = 0;
  for (auto &block : *blockList)
    for (auto &insn : block.insnList) {
      insn.ID = insnID;
      insnID += 2;
    }
}
} /* namespace gbe */
