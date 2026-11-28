# Copyright (c) 2026 The air2 authors
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(air2 VERSION 0.1.0 LANGUAGES C CXX)

option(AIR2_BUILD_SHARED "Link air2::air2 against shared libair2 instead of staticlib" OFF)
option(AIR2_BUILD_TESTS "Build standalone C99 ABI test executable" ON)

find_program(CARGO_EXECUTABLE cargo REQUIRED)

if(CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
  set(AIR2_CARGO_PROFILE_FLAG "--release")
  set(AIR2_CARGO_TARGET_SUBDIR "release")
else()
  set(AIR2_CARGO_PROFILE_FLAG "")
  set(AIR2_CARGO_TARGET_SUBDIR "debug")
endif()

set(AIR2_CARGO_TARGET_DIR "${CMAKE_CURRENT_SOURCE_DIR}/target/${AIR2_CARGO_TARGET_SUBDIR}")
if(AIR2_BUILD_SHARED)
  set(AIR2_LIB_FILE "${AIR2_CARGO_TARGET_DIR}/${CMAKE_SHARED_LIBRARY_PREFIX}air2${CMAKE_SHARED_LIBRARY_SUFFIX}")
  set(AIR2_LIB_KIND SHARED)
else()
  set(AIR2_LIB_FILE "${AIR2_CARGO_TARGET_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}air2${CMAKE_STATIC_LIBRARY_SUFFIX}")
  set(AIR2_LIB_KIND STATIC)
endif()

add_custom_command(
  OUTPUT "${AIR2_LIB_FILE}"
  COMMAND "${CARGO_EXECUTABLE}" build -p air2-capi ${AIR2_CARGO_PROFILE_FLAG}
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Building libair2 via Cargo"
  VERBATIM
)
add_custom_target(air2_cargo_build ALL DEPENDS "${AIR2_LIB_FILE}")

add_library(air2::air2 ${AIR2_LIB_KIND} IMPORTED GLOBAL)
set_target_properties(air2::air2 PROPERTIES
  IMPORTED_LOCATION "${AIR2_LIB_FILE}"
  INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
add_dependencies(air2::air2 air2_cargo_build)

if(NOT AIR2_BUILD_SHARED)
  find_program(LLVM_CONFIG_EXECUTABLE
    NAMES llvm-config-23 llvm-config-22 llvm-config-21 llvm-config-20 llvm-config-19 llvm-config
    HINTS "$ENV{AIR2_LLVM_CONFIG}" "$ENV{LLVM_CONFIG}" /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin
  )
  if(LLVM_CONFIG_EXECUTABLE)
    execute_process(
      COMMAND "${LLVM_CONFIG_EXECUTABLE}" --ldflags
      OUTPUT_VARIABLE AIR2_LLVM_LDFLAGS_RAW
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    string(REPLACE "\n" " " AIR2_LLVM_LDFLAGS_RAW "${AIR2_LLVM_LDFLAGS_RAW}")
    separate_arguments(AIR2_LLVM_LDFLAGS UNIX_COMMAND "${AIR2_LLVM_LDFLAGS_RAW}")
    target_link_options(air2::air2 INTERFACE ${AIR2_LLVM_LDFLAGS})

    execute_process(
      COMMAND "${LLVM_CONFIG_EXECUTABLE}" --libs core bitreader scalaropts transformutils analysis passes support
      OUTPUT_VARIABLE AIR2_LLVM_LIBS_RAW
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    string(REPLACE "\n" " " AIR2_LLVM_LIBS_RAW "${AIR2_LLVM_LIBS_RAW}")
    separate_arguments(AIR2_LLVM_LIBS UNIX_COMMAND "${AIR2_LLVM_LIBS_RAW}")
    target_link_libraries(air2::air2 INTERFACE ${AIR2_LLVM_LIBS})
  endif()
  if(APPLE)
    target_link_libraries(air2::air2 INTERFACE c++ m pthread)
  else()
    target_link_libraries(air2::air2 INTERFACE stdc++ m pthread dl)
  endif()
endif()

if(AIR2_BUILD_TESTS)
  enable_testing()
  add_executable(air2_capi_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/capi_test.c")
  set_target_properties(air2_capi_test PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
  target_link_libraries(air2_capi_test PRIVATE air2::air2)
  add_test(
    NAME air2_capi_test
    COMMAND air2_capi_test "${CMAKE_CURRENT_SOURCE_DIR}/crates/air2-naga/tests/fixtures/real_apple_kernels.metallib"
  )
endif()

include(GNUInstallDirs)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/include/air2.h" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES "${AIR2_LIB_FILE}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
