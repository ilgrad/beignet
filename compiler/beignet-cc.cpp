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
 * \file beignet-cc.cpp
 * Compiles a file with OpenCL C without the GPU: for the kernels of the driver
 * itself, for tests and to look at the results
 */

#include "gbe.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <unistd.h>

static const char usage[] = "beignet-cc [-t DEVICE] [-p OPTIONS] -o OUTPUT INPUT.cl\n"
                            "  -t DEVICE   PCI id of the GPU, like 0x0166 (Ivy Bridge) or 0x0412 (Haswell).\n"
                            "              Without it the output is LLVM bitcode for all of them\n"
                            "  -p OPTIONS  build options as for clBuildProgram\n";

int main(int argc, char **argv) {
  uint32_t device = 0;
  const char *output = nullptr, *options = "";
  for (int opt; (opt = getopt(argc, argv, "t:p:o:")) != -1;) switch (opt) {
    case 't': device = std::strtoul(optarg, nullptr, 16); break;
    case 'p': options = optarg; break;
    case 'o': output = optarg; break;
    default: std::cerr << usage; return 2;
    }
  if (!output || optind + 1 != argc) {
    std::cerr << usage;
    return 2;
  }

  std::ifstream file(argv[optind]);
  if (!file) {
    std::cerr << "beignet-cc: cannot read " << argv[optind] << "\n";
    return 1;
  }
  const std::string source(std::istreambuf_iterator<char>(file), {});

  setenv("OCL_CACHE_DIR", "", 1); // always compile
  char *log = nullptr, *binary = nullptr;
  gbe_program program = device ? gbe_program_new_from_source(device, source.c_str(), options, &log)
                               : gbe_program_compile_from_source(device, source.c_str(), nullptr, options, &log);
  if (log) std::cerr << log;
  if (!program) return 1;
  const size_t size = gbe_program_serialize(program, device ? GBE_BINARY_EXECUTABLE : GBE_BINARY_OBJECT, &binary);
  std::ofstream result(output, std::ios::binary);
  result.write(binary, size);
  result.close();
  gbe_program_delete(program);
  free(log);
  free(binary);
  if (size && result) return 0;
  std::cerr << "beignet-cc: cannot write " << output << "\n";
  return 1;
}
