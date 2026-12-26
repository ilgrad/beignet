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
 * \file data_file.hpp
 * The files that belong to the driver: the OpenCL C library and its headers
 */

#ifndef __GBE_DATA_FILE_HPP__
#define __GBE_DATA_FILE_HPP__

#include <string>

namespace gbe {
/*! Path of a file next to the driver, so the folder can be moved anywhere. An
   *  environment variable can name another file */
std::string dataFile(const char *variable, const char *name);
} /* namespace gbe */

#endif /* __GBE_DATA_FILE_HPP__ */
