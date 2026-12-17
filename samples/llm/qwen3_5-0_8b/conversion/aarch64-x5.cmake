# RDK X5 (8x Cortex-A55, Ubuntu 22.04 / glibc 2.35) cross toolchain.
# X5_CROSS_ROOT points at a directory where the Ubuntu cross packages were unpacked
# with `dpkg -x` (see conversion/setup_server.sh), so no root is needed.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

if(NOT DEFINED X5_CROSS_ROOT)
  set(X5_CROSS_ROOT "$ENV{X5_CROSS_ROOT}")
endif()
set(CMAKE_TRY_COMPILE_PLATFORM_VARIABLES X5_CROSS_ROOT)

set(_bin "${X5_CROSS_ROOT}/usr/bin/aarch64-linux-gnu")
set(CMAKE_C_COMPILER   "${_bin}-gcc-11")
set(CMAKE_CXX_COMPILER "${_bin}-g++-11")
set(CMAKE_AR     "${_bin}-ar"     CACHE FILEPATH "")
set(CMAKE_RANLIB "${_bin}-ranlib" CACHE FILEPATH "")
set(CMAKE_STRIP  "${_bin}-strip"  CACHE FILEPATH "")
set(CMAKE_SYSROOT "${X5_CROSS_ROOT}")

set(_inc "-idirafter ${X5_CROSS_ROOT}/usr/aarch64-linux-gnu/include")
# Cortex-A55 r1/r2: ARMv8.2-A + fp16 + dotprod, no i8mm, no SVE.
set(CMAKE_C_FLAGS_INIT   "-mtune=cortex-a55 -B${X5_CROSS_ROOT}/usr/aarch64-linux-gnu/lib ${_inc}")
set(CMAKE_CXX_FLAGS_INIT "-mtune=cortex-a55 -B${X5_CROSS_ROOT}/usr/aarch64-linux-gnu/lib ${_inc}")
set(CMAKE_EXE_LINKER_FLAGS_INIT    "-L${X5_CROSS_ROOT}/usr/aarch64-linux-gnu/lib")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-L${X5_CROSS_ROOT}/usr/aarch64-linux-gnu/lib")

set(CMAKE_FIND_ROOT_PATH "${X5_CROSS_ROOT}/usr/aarch64-linux-gnu")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
