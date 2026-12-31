/**
 * \file spirv_reader.cpp
 * SPIR-V becomes LLVM IR with the translator of Khronos. Its instructions turn
 * into calls of OpenCL C functions, so the library is the same as for a source.
 */

#include "llvm/spirv_reader.hpp"

#include <LLVMSPIRVLib.h>

#include <bit>
#include <cstring>
#include <sstream>

#include <llvm/ADT/FloatingPointMode.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/TargetParser/Triple.h>

namespace gbe {
static constexpr uint32_t magic = 0x07230203;
static constexpr uint32_t physical32 = 1; // the addressing model

/*! The words may have the other byte order. Empty if it is not SPIR-V */
static std::string normalize(std::string_view data) {
  std::string words(data);
  uint32_t word = 0;
  if (words.size() < 5 * sizeof(word) || words.size() % sizeof(word) != 0) return "";
  memcpy(&word, words.data(), sizeof(word));
  if (word == magic) return words;
  if (std::byteswap(word) != magic) return "";
  for (size_t i = 0; i < words.size(); i += sizeof(word)) {
    memcpy(&word, &words[i], sizeof(word));
    word = std::byteswap(word);
    memcpy(&words[i], &word, sizeof(word));
  }
  return words;
}

bool findSpecConstants(std::string_view data, std::vector<gbe_spec_constant> &constants) {
  const std::string words = normalize(data);
  if (words.empty()) return false;
  std::istringstream in(words);
  std::vector<llvm::SpecConstInfoTy> found;
  if (!llvm::getSpecConstInfo(in, found)) return false;
  for (const llvm::SpecConstInfoTy &constant : found) constants.push_back({constant.ID, constant.Size, 0, false});
  return true;
}

static SPIRV::TranslatorOpts makeOptions(std::span<const gbe_spec_constant> constants) {
  using SPIRV::ExtensionID;
  SPIRV::TranslatorOpts options(SPIRV::VersionNumber::SPIRV_1_4);
  for (const ExtensionID extension :
       {ExtensionID::SPV_KHR_bit_instructions, ExtensionID::SPV_KHR_expect_assume,
        ExtensionID::SPV_KHR_integer_dot_product, ExtensionID::SPV_KHR_linkonce_odr,
        ExtensionID::SPV_KHR_no_integer_wrap_decoration, ExtensionID::SPV_KHR_subgroup_rotate})
    options.setAllowedToUseExtension(extension);
  options.setDesiredBIsRepresentation(SPIRV::BIsRepresentation::OpenCL20);
  options.enableGenArgNameMD();
  for (const gbe_spec_constant &constant : constants)
    if (constant.is_set) options.setSpecConst(constant.id, constant.value);
  return options;
}

/*! OpGetNumPipePackets and OpGetMaxPipePackets are for all pipes, the library has a function for each kind. The
 *  translator always takes that for pipes which a kernel writes */
static void separatePipeQueries(llvm::Module &module) {
  for (const std::string name : {"__get_pipe_num_packets_", "__get_pipe_max_packets_"})
    if (llvm::Function *function = module.getFunction(name + "wo"))
      for (llvm::User *user : llvm::make_early_inc_range(function->users())) {
        auto *call = llvm::cast<llvm::CallBase>(user);
        const bool is_read =
            llvm::cast<llvm::TargetExtType>(call->getArgOperand(0)->getType())->getIntParameter(0) == 0;
        if (is_read) call->setCalledFunction(module.getOrInsertFunction(name + "ro", call->getFunctionType()));
      }
}

std::unique_ptr<llvm::Module> readSpirv(llvm::LLVMContext &context, std::string_view data,
                                        std::span<const gbe_spec_constant> constants, std::string &log) {
  const std::string words = normalize(data);
  std::istringstream in(words);
  const auto report = SPIRV::getSpirvReport(in);
  if (!report) {
    log += "error: this is not a SPIR-V module\n";
    return nullptr;
  }
  if (report->AddrModel != physical32) {
    log += "error: the pointers of this device have 32 bits, SPIR-V must have the addressing model Physical32\n";
    return nullptr;
  }
  in.clear();
  in.seekg(0);
  llvm::Module *module = nullptr;
  std::string message;
  const bool done = llvm::readSpirv(context, makeOptions(constants), in, module, message);
  std::unique_ptr<llvm::Module> result(module);
  if (!done || !result) {
    log += "error: cannot read SPIR-V: " + message + "\n";
    return nullptr;
  }
  result->setTargetTriple(llvm::Triple("spir"));
  if (llvm::Function *printf = result->getFunction("printf")) printf->setName("__gen_ocl_printf_stub");
  // As in a source and in the library: LLVM inlines only between functions that have the same ones
  llvm::AttrBuilder attributes(context);
  attributes.addAttribute("no-builtins");
  attributes.addDenormalFPEnvAttr(
      llvm::DenormalFPEnv(llvm::DenormalMode::getIEEE(), llvm::DenormalMode::getPreserveSign()));
  for (llvm::Function &function : *result) {
    function.addFnAttrs(attributes);
    // names are optional in SPIR-V, the library linker needs them
    if (!function.hasName()) function.setName("unnamed_function");
  }
  separatePipeQueries(*result);
  for (llvm::GlobalVariable &variable : result->globals()) // read-only memory, SPIR-V does not repeat it
    if (variable.getAddressSpace() == 2) variable.setConstant(true);
  return result;
}
} /* namespace gbe */
