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
 * \file gbe.cpp
 * The C interface of the compiler
 */

#include "gbe.h"
#include "backend/program.hpp"
#include "llvm/clang_frontend.hpp"
#include "llvm/spirv_reader.hpp"
#include "program_cache.hpp"
#include "sys/cvar.hpp"

#include <cstring>
#include <fstream>
#include <iostream>

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/TargetParser/Triple.h>

using namespace gbe;

BVAR(OCL_OUTPUT_BUILD_LOG, false);

static Program *unwrap(gbe_program program) { return reinterpret_cast<Program *>(program); }
static const Kernel *unwrap(gbe_kernel kernel) { return reinterpret_cast<const Kernel *>(kernel); }
static gbe_program wrap(std::unique_ptr<Program> program) { return reinterpret_cast<gbe_program>(program.release()); }

/*! Memory for C */
static char *copyOf(std::string_view data) {
  char *copy = static_cast<char *>(malloc(data.size() + 1));
  if (copy) {
    memcpy(copy, data.data(), data.size());
    copy[data.size()] = 0;
  }
  return copy;
}

/*! Collects messages and hands them over at the end of the call */
class Log {
public:
  explicit Log(char **out) : out(out) {}
  ~Log() {
    if (OCL_OUTPUT_BUILD_LOG) std::cerr << text;
    if (out) *out = copyOf(text);
  }
  std::string text;

private:
  char **out;
};

static std::unique_ptr<Program> compile(uint32_t deviceID, const char *source, const char *headerDir,
                                        const BuildOptions &options, std::string &log) {
  auto context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<llvm::Module> module = compileSource(*context, source, headerDir ? headerDir : "", options, log);
  if (!module) return nullptr;
  auto program = std::make_unique<Program>(deviceID);
  program->setModule(std::move(context), std::move(module));
  return program;
}

static bool build(Program &program, const BuildOptions &options, std::string &log) {
  if (!options.asmFile.empty()) std::ofstream(options.asmFile); // the kernels append their code
  return program.build(options, log);
}

static std::unique_ptr<Program> readLLVM(uint32_t deviceID, std::unique_ptr<llvm::MemoryBuffer> data,
                                         std::string &log) {
  auto context = std::make_unique<llvm::LLVMContext>();
  llvm::SMDiagnostic error;
  std::unique_ptr<llvm::Module> module = llvm::parseIR(*data, error, *context);
  if (!module) {
    log += "error: not LLVM IR: " + error.getMessage().str() + "\n";
    return nullptr;
  }
  // Other files name it in full, the library does not
  const llvm::Triple triple(module->getTargetTriple());
  if (triple.getArch() == llvm::Triple::spir) module->setTargetTriple(llvm::Triple("spir"));
  auto program = std::make_unique<Program>(deviceID);
  program->setModule(std::move(context), std::move(module));
  return program;
}

gbe_program gbe_program_new_from_source(uint32_t device_id, const char *source, const char *options, char **out) {
  Log log(out);
  BuildOptions parsed;
  if (!parseBuildOptions(options ? options : "", parsed, log.text)) return nullptr;
  const ProgramCache cache(device_id, source, parsed);
  std::unique_ptr<Program> program = cache.read(log.text);
  if (program) return wrap(std::move(program));
  program = compile(device_id, source, nullptr, parsed, log.text);
  if (!program || !build(*program, parsed, log.text)) return nullptr;
  program->releaseModule();
  cache.write(*program, log.text);
  return wrap(std::move(program));
}

gbe_program gbe_program_compile_from_source(uint32_t device_id, const char *source, const char *header_dir,
                                            const char *options, char **out) {
  Log log(out);
  BuildOptions parsed;
  if (!parseBuildOptions(options ? options : "", parsed, log.text)) return nullptr;
  return wrap(compile(device_id, source, header_dir, parsed, log.text));
}

gbe_program gbe_program_new_from_llvm_file(uint32_t device_id, const char *path, char **out) {
  Log log(out);
  auto file = llvm::MemoryBuffer::getFile(path);
  if (!file) {
    log.text += std::string("error: cannot read ") + path + ": " + file.getError().message() + "\n";
    return nullptr;
  }
  std::unique_ptr<Program> program = readLLVM(device_id, std::move(*file), log.text);
  if (!program || !program->build({}, log.text)) return nullptr;
  return wrap(std::move(program));
}

gbe_program gbe_program_new_from_binary(uint32_t device_id, const char *data, size_t size) {
  auto program = std::make_unique<Program>(device_id);
  return program->read({data, size}) ? wrap(std::move(program)) : nullptr;
}

gbe_program gbe_program_new_from_bitcode(uint32_t device_id, const char *data, size_t size) {
  if (size < 2) return nullptr;
  std::string log;
  return wrap(readLLVM(device_id, llvm::MemoryBuffer::getMemBufferCopy({data + 1, size - 1}), log));
}

bool gbe_check_spirv(const char *data, size_t size, gbe_spec_constant **constants, uint32_t *constant_num) {
  std::vector<gbe_spec_constant> found;
  if (!findSpecConstants({data, size}, found)) return false;
  *constants = static_cast<gbe_spec_constant *>(calloc(found.size() + 1, sizeof(gbe_spec_constant)));
  if (*constants) std::copy(found.begin(), found.end(), *constants);
  *constant_num = found.size();
  return *constants != nullptr;
}

gbe_program gbe_program_new_from_spirv(uint32_t device_id, const char *data, size_t size,
                                       const gbe_spec_constant *constants, uint32_t constant_num, char **out) {
  Log log(out);
  auto context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<llvm::Module> module = readSpirv(*context, {data, size}, {constants, constant_num}, log.text);
  if (!module) return nullptr;
  auto program = std::make_unique<Program>(device_id);
  program->setModule(std::move(context), std::move(module));
  return wrap(std::move(program));
}

gbe_program gbe_program_new_empty(uint32_t device_id) { return wrap(std::make_unique<Program>(device_id)); }

bool gbe_program_link(gbe_program dst, gbe_program src, char **out) {
  Log log(out);
  return unwrap(dst)->link(*unwrap(src), log.text);
}

/*! The options of clLinkProgram that are not for the compiler */
static std::string withoutLinkOptions(const char *options) {
  std::string text = options ? options : "";
  for (const std::string_view name : {"-create-library", "-enable-link-options"})
    if (const size_t pos = text.find(name); pos != std::string::npos) text.erase(pos, name.size());
  return text;
}

bool gbe_program_build(gbe_program program, const char *options, char **out) {
  Log log(out);
  BuildOptions parsed;
  return parseBuildOptions(withoutLinkOptions(options), parsed, log.text) && build(*unwrap(program), parsed, log.text);
}

bool gbe_check_options(const char *options, char **out) {
  Log log(out);
  BuildOptions parsed;
  return parseBuildOptions(withoutLinkOptions(options), parsed, log.text) && checkClangOptions(parsed, log.text);
}

size_t gbe_program_serialize(gbe_program program, enum gbe_binary_type type, char **data) {
  std::string binary;
  if (type == GBE_BINARY_EXECUTABLE)
    binary = unwrap(program)->write();
  else if (binary = unwrap(program)->getBitcode(); !binary.empty())
    binary.insert(0, 1, char(type));
  *data = binary.empty() ? nullptr : copyOf(binary);
  return *data ? binary.size() : 0;
}

void gbe_program_delete(gbe_program program) { delete unwrap(program); }

size_t gbe_program_get_global_constant_size(gbe_program program) {
  return unwrap(program)->getConstantSet().getDataSize();
}
void gbe_program_get_global_constant_data(gbe_program program, char *mem) {
  unwrap(program)->getConstantSet().getData(mem);
}
size_t gbe_program_get_variables_size(gbe_program program) {
  return program ? unwrap(program)->getVariableSet().getDataSize() : 0;
}
void gbe_program_get_variables_data(gbe_program program, char *mem) { unwrap(program)->getVariableSet().getData(mem); }
static size_t getAddresses(const ir::ConstantSet &set, const uint32_t **places) {
  *places = set.getAddresses().data();
  return set.getAddresses().size();
}
size_t gbe_program_get_constant_addresses(gbe_program program, const uint32_t **places) {
  return getAddresses(unwrap(program)->getConstantSet(), places);
}
size_t gbe_program_get_variable_addresses(gbe_program program, const uint32_t **places) {
  return getAddresses(unwrap(program)->getVariableSet(), places);
}
uint32_t gbe_program_get_kernel_num(gbe_program program) { return program ? unwrap(program)->getKernelNum() : 0; }
gbe_kernel gbe_program_get_kernel(gbe_program program, uint32_t id) {
  return reinterpret_cast<gbe_kernel>(const_cast<Kernel *>(unwrap(program)->getKernel(id)));
}

const char *gbe_kernel_get_name(gbe_kernel kernel) { return unwrap(kernel)->name.c_str(); }
const char *gbe_kernel_get_attributes(gbe_kernel kernel) { return unwrap(kernel)->functionAttributes.c_str(); }
const char *gbe_kernel_get_code(gbe_kernel kernel) { return unwrap(kernel)->code.data(); }
size_t gbe_kernel_get_code_size(gbe_kernel kernel) { return unwrap(kernel)->code.size(); }
void gbe_kernel_get_code_for_large_buffers(gbe_kernel kernel, char *code) {
  const std::string changed = unwrap(kernel)->getCodeForLargeBuffers();
  std::ranges::copy(changed, code);
}

/*! An empty one for an id that does not exist */
static const KernelArgument &argument(gbe_kernel kernel, uint32_t id) {
  static const KernelArgument none = [] {
    KernelArgument arg;
    arg.type = GBE_ARG_INVALID;
    return arg;
  }();
  return id < unwrap(kernel)->args.size() ? unwrap(kernel)->args[id] : none;
}

uint32_t gbe_kernel_get_arg_num(gbe_kernel kernel) { return unwrap(kernel)->args.size(); }
void *gbe_kernel_get_arg_info(gbe_kernel kernel, uint32_t arg_id, uint32_t value) {
  const KernelArgument::ArgInfo &info = argument(kernel, arg_id).info;
  switch (value) {
  case GBE_GET_ARG_INFO_ADDRSPACE: return reinterpret_cast<void *>(uintptr_t(info.addrSpace));
  case GBE_GET_ARG_INFO_TYPESIZE: return reinterpret_cast<void *>(uintptr_t(info.typeSize));
  case GBE_GET_ARG_INFO_ACCESS: return const_cast<char *>(info.accessQual.c_str());
  case GBE_GET_ARG_INFO_TYPE: return const_cast<char *>(info.typeName.c_str());
  case GBE_GET_ARG_INFO_TYPEQUAL: return const_cast<char *>(info.typeQual.c_str());
  case GBE_GET_ARG_INFO_NAME: return const_cast<char *>(info.argName.c_str());
  }
  return nullptr;
}
uint32_t gbe_kernel_get_arg_size(gbe_kernel kernel, uint32_t arg_id) { return argument(kernel, arg_id).size; }
uint32_t gbe_kernel_get_arg_align(gbe_kernel kernel, uint32_t arg_id) { return argument(kernel, arg_id).align; }
enum gbe_arg_type gbe_kernel_get_arg_type(gbe_kernel kernel, uint32_t arg_id) { return argument(kernel, arg_id).type; }
uint8_t gbe_kernel_get_arg_bti(gbe_kernel kernel, uint32_t arg_id) { return argument(kernel, arg_id).bti; }
uint8_t gbe_kernel_get_arg_view(gbe_kernel kernel, uint32_t arg_id) { return argument(kernel, arg_id).view; }
bool gbe_kernel_use_blocks(gbe_kernel kernel) { return unwrap(kernel)->useBlocks; }

uint32_t gbe_kernel_get_simd_width(gbe_kernel kernel) { return unwrap(kernel)->simdWidth; }
const uint32_t *gbe_kernel_get_lane_order(gbe_kernel kernel) { return unwrap(kernel)->laneOrder.data(); }
int32_t gbe_kernel_get_curbe_size(gbe_kernel kernel) { return unwrap(kernel)->curbeSize; }
int32_t gbe_kernel_get_curbe_offset(gbe_kernel kernel, enum gbe_curbe_type type, uint32_t sub_type) {
  return unwrap(kernel)->getCurbeOffset(type, sub_type);
}
int32_t gbe_kernel_get_stack_size(gbe_kernel kernel) { return unwrap(kernel)->stackSize; }
int32_t gbe_kernel_get_scratch_size(gbe_kernel kernel) { return unwrap(kernel)->scratchSize; }
uint32_t gbe_kernel_get_global_memory_bti(gbe_kernel kernel) { return unwrap(kernel)->globalMemoryBti; }
uint32_t gbe_kernel_get_variables_bti(gbe_kernel kernel) { return unwrap(kernel)->variablesBti; }
bool gbe_kernel_use_slm(gbe_kernel kernel) { return unwrap(kernel)->useSLM; }
int32_t gbe_kernel_get_slm_size(gbe_kernel kernel) { return unwrap(kernel)->slmSize; }
void gbe_kernel_get_compile_wg_size(gbe_kernel kernel, size_t wg_size[3]) {
  std::copy_n(unwrap(kernel)->compileWgSize, 3, wg_size);
}
bool gbe_kernel_wants_uniform_groups(gbe_kernel kernel) { return unwrap(kernel)->uniformGroups; }

size_t gbe_kernel_get_sampler_size(gbe_kernel kernel) { return unwrap(kernel)->samplerSet.getDataSize(); }
void gbe_kernel_get_sampler_data(gbe_kernel kernel, uint32_t *samplers) {
  unwrap(kernel)->samplerSet.getData(samplers);
}
size_t gbe_kernel_get_image_size(gbe_kernel kernel) { return unwrap(kernel)->imageSet.getDataSize(); }
void gbe_kernel_get_image_data(gbe_kernel kernel, ImageInfo *images) { unwrap(kernel)->imageSet.getData(images); }

static const ir::PrintfSet *printfSet(void *info) { return static_cast<const ir::PrintfSet *>(info); }
uint32_t gbe_kernel_get_printf_num(gbe_kernel kernel) { return unwrap(kernel)->printfSet.size(); }
uint8_t gbe_kernel_get_printf_bti(gbe_kernel kernel) { return unwrap(kernel)->printfSet.getBufBTI(); }
void *gbe_dup_printfset(gbe_kernel kernel) { return new ir::PrintfSet(unwrap(kernel)->printfSet); }
void gbe_release_printfset(void *info) { delete printfSet(info); }
void gbe_output_printf(void *info, void *buffer) { printfSet(info)->outputPrintf(buffer); }
