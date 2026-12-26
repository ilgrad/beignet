/**
 * \file spirv_reader.hpp
 * SPIR-V, the intermediate language of clCreateProgramWithIL
 */

#ifndef __GBE_SPIRV_READER_HPP__
#define __GBE_SPIRV_READER_HPP__

#include "gbe.h"

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llvm {
class LLVMContext;
class Module;
} // namespace llvm

namespace gbe {
/*! false if it is not a SPIR-V module */
bool findSpecConstants(std::string_view data, std::vector<gbe_spec_constant> &constants);

/*! nullptr if the module is wrong or needs something that this device does not have */
std::unique_ptr<llvm::Module> readSpirv(llvm::LLVMContext &context, std::string_view data,
                                        std::span<const gbe_spec_constant> constants, std::string &log);
} /* namespace gbe */

#endif /* __GBE_SPIRV_READER_HPP__ */
