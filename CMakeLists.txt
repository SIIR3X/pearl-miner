cmake_minimum_required(VERSION 3.22)
project(pearl_miner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  # One self-contained executable: static C runtime, static CUDA runtime.
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)
  set(PEARL_WARNINGS "")
else()
  set(PEARL_WARNINGS -Wall -Wextra)
endif()

# Jackpot tile geometry of the Tensor kernel (see src/cuda/gpu_miner.h). 1 = 8x16 lane tiles (each lane
# hashes the tile its accumulators hold), 0 = contiguous 16x16 tiles (v11). The host reads it too (patterns,
# hit check, proof rows), so it is a definition for every target and language. A value already passed in
# CMAKE_CUDA_FLAGS / CMAKE_CXX_FLAGS (-DPEARL_LANETILE=...) takes precedence; it must then be in both.
set(PEARL_LANETILE 1 CACHE STRING "Tensor-kernel jackpot tiles: 1 = 8x16 lane tiles, 0 = 16x16 contiguous")
set_property(CACHE PEARL_LANETILE PROPERTY STRINGS 0 1)
if(CMAKE_CXX_FLAGS MATCHES "PEARL_LANETILE" OR CMAKE_CUDA_FLAGS MATCHES "PEARL_LANETILE")
  if(NOT (CMAKE_CXX_FLAGS MATCHES "PEARL_LANETILE" AND CMAKE_CUDA_FLAGS MATCHES "PEARL_LANETILE"))
    message(FATAL_ERROR "PEARL_LANETILE given in only one of CMAKE_CXX_FLAGS / CMAKE_CUDA_FLAGS: the host and the kernel must agree")
  endif()
  message(STATUS "PEARL_LANETILE: taken from CMAKE_*_FLAGS")
else()
  add_compile_definitions(PEARL_LANETILE=${PEARL_LANETILE})
  message(STATUS "PEARL_LANETILE=${PEARL_LANETILE}")
endif()

# Linux distributable (linux/build-dist.sh, docs/LINUX.md): one pearl-miner file with Tor, lyrebird,
# the bridge list and the hand-SASS cubin embedded; static libstdc++/libgcc, OpenSSL and CUDA
# runtime, so that only glibc and the driver's libcuda stay dynamic. The hand-SASS pipeline is off
# (the checked-in kernels/gemm_sm89_hand.cubin is embedded instead, as on Windows).
option(PEARL_DIST "Linux: build the distributable pearl-miner (embedded files, static libraries)" OFF)
if(PEARL_DIST AND NOT WIN32)
  set(OPENSSL_USE_STATIC_LIBS TRUE)
  set(PEARL_SASS OFF CACHE BOOL "Build and load the hand-SASS gemm_kernel<false> by default (sm_89)" FORCE)
endif()

set(PEARL_VERSION "1.0.0")
# C++ only (the resource compiler and nvcc get the version through configure_file / not at all).
add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:PEARL_VERSION="${PEARL_VERSION}">)

find_package(Threads REQUIRED)
add_library(pearl_core STATIC src/core/blake3.cpp src/core/pearl.cpp src/core/gzip.cpp)
target_compile_options(pearl_core PRIVATE ${PEARL_WARNINGS})
target_link_libraries(pearl_core Threads::Threads)

add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core pearl_core)

# Pool client: OpenSSL for TLS, nlohmann/json (third_party) for JSON.
find_package(OpenSSL REQUIRED)
add_library(pearl_net STATIC src/net/tor_stream.cpp src/net/tor_process.cpp src/net/stratum.cpp)
target_compile_options(pearl_net PRIVATE ${PEARL_WARNINGS})
target_link_libraries(pearl_net pearl_core OpenSSL::SSL OpenSSL::Crypto Threads::Threads)
if(WIN32)
  target_link_libraries(pearl_net ws2_32 crypt32)
endif()

add_executable(test_net tests/test_net.cpp)
target_link_libraries(test_net pearl_net)

enable_testing()
file(GLOB PEARL_VECTORS ${CMAKE_SOURCE_DIR}/tests/vectors/*.txt)
add_test(NAME core COMMAND test_core ${PEARL_VECTORS})
if(NOT WIN32)
  add_test(NAME net COMMAND sh -c "$<TARGET_FILE:test_net> gztest && gzip -dc gztest.gz | cmp - gztest.ref")
endif()

# The GPU part is only built if a CUDA compiler is present.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  # RTX 20 (sm_75), RTX 30 (sm_86), RTX 40 (sm_89), RTX 50 (sm_120). Older
  # cards (sm_50 and up) need a CUDA 12 toolkit: see windows/build.ps1. Must
  # be set before the language is enabled, otherwise CMake picks its own default.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 86 89 120 CACHE STRING "CUDA architectures")
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  add_library(pearl_gpu STATIC src/cuda/gpu_miner.cu src/cuda/prep_kernels.cu)
  # Driver API (cuModuleLoadData/cuLaunchKernel) for the hand-SASS gemm_kernel<false>
  # override, see docs/SASS_PIPELINE.md.
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(pearl_gpu pearl_core CUDA::cuda_driver)
  # ptxas register-allocation aggressiveness: measured +~1pp IMMA util on the
  # Tensor kernel (sm_89) at no cost in registers/spill. Harmless on other archs.
  target_compile_options(pearl_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--register-usage-level=8>)

  # Hand-SASS gemm_kernel<false> (sm_89, docs/SASS_PIPELINE.md): after pearl_gpu is built, the target
  # `hand_cubin` (part of `all`) extracts the compiled sm_89 cubin, applies
  # tools/sass/transforms/tp_poll.py (shape-based poll rewrite) with CuAssembler and writes
  # build/gemm_hand.sm_89.cubin. The binaries load that path by default; env
  # PEARL_SASS_CUBIN=<path> overrides it, PEARL_SASS_CUBIN=off disables it. If the
  # pipeline cannot run or the transform no longer matches the ptxas output, the
  # build still succeeds, no cubin is written (reason in <cubin>.status) and the
  # binaries use the compiled kernel.
  option(PEARL_SASS "Build and load the hand-SASS gemm_kernel<false> by default (sm_89)" ON)
  set(PEARL_CUASM_DIR "$ENV{HOME}/CuAssembler" CACHE PATH "CuAssembler checkout used by the hand-SASS pipeline (read-only)")
  set(PEARL_SASS_TRANSFORM "${CMAKE_SOURCE_DIR}/tools/sass/transforms/tp_poll.py" CACHE FILEPATH "Transform applied to the compiled gemm_kernel<false>")
  set(PEARL_HAND_CUBIN "${CMAKE_BINARY_DIR}/gemm_hand.sm_89.cubin")
  if(PEARL_SASS AND NOT WIN32 AND "89" IN_LIST CMAKE_CUDA_ARCHITECTURES)
    set(_pearl_sass_default "${PEARL_HAND_CUBIN}")
  else()
    set(_pearl_sass_default "")
    if(PEARL_SASS AND WIN32)
      message(STATUS "Hand-SASS pipeline runs on Linux only: PearlMiner.exe embeds the prebuilt kernels/gemm_sm89_hand.cubin instead (PEARL_EMBED_HAND_CUBIN)")
    elseif(PEARL_SASS)
      message(STATUS "Hand-SASS cubin disabled (needs sm_89 in CMAKE_CUDA_ARCHITECTURES)")
    endif()
  endif()
  set(PEARL_SASS_CUBIN "" CACHE FILEPATH "Compiled-in default hand-SASS cubin path (empty = the cubin built by hand_cubin when PEARL_SASS=ON; env PEARL_SASS_CUBIN overrides)")
  if(PEARL_SASS_CUBIN)
    set(_pearl_sass_path "${PEARL_SASS_CUBIN}")
  else()
    set(_pearl_sass_path "${_pearl_sass_default}")
  endif()
  if(_pearl_sass_path)
    target_compile_definitions(pearl_gpu PRIVATE PEARL_SASS_CUBIN_DEFAULT="${_pearl_sass_path}")
  endif()
  if(_pearl_sass_default)
    file(GLOB PEARL_SASS_TOOLS ${CMAKE_SOURCE_DIR}/tools/sass/*.sh ${CMAKE_SOURCE_DIR}/tools/sass/*.py)
    add_custom_command(
      OUTPUT ${CMAKE_BINARY_DIR}/gemm_hand.stamp
      COMMAND ${CMAKE_COMMAND} -E env "PATH=${CUDAToolkit_BIN_DIR}:$ENV{PATH}" "CUASM_DIR=${PEARL_CUASM_DIR}"
              bash ${CMAKE_SOURCE_DIR}/tools/sass/make_hand_cubin.sh
              $<TARGET_FILE:pearl_gpu> ${CMAKE_BINARY_DIR} ${PEARL_SASS_TRANSFORM} ${PEARL_HAND_CUBIN}
      COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_BINARY_DIR}/gemm_hand.stamp
      DEPENDS pearl_gpu ${PEARL_SASS_TRANSFORM} ${PEARL_SASS_TOOLS}
      COMMENT "Hand-SASS gemm_kernel<false> -> ${PEARL_HAND_CUBIN}"
      VERBATIM)
    add_custom_target(hand_cubin ALL DEPENDS ${CMAKE_BINARY_DIR}/gemm_hand.stamp)
  endif()

  add_executable(test_gpu tests/test_gpu.cpp)
  target_link_libraries(test_gpu pearl_gpu)
  add_test(NAME gpu COMMAND test_gpu)

  add_executable(bench src/apps/bench.cpp)
  target_link_libraries(bench pearl_gpu)

  add_library(pearl_engine STATIC src/apps/engine.cpp)
  target_link_libraries(pearl_engine pearl_gpu pearl_net)

  if(WIN32)
    # Windows interface, with Tor and the WebTunnel client embedded as resources.
    if(NOT TOR_BUNDLE_DIR)
      message(FATAL_ERROR "Set TOR_BUNDLE_DIR to the unpacked Tor Expert Bundle for Windows")
    endif()
    # Prebuilt hand-SASS cubin (sm_89) from the Linux build, see windows/export_hand_cubin.sh and
    # docs/WINDOWS.md. Embedded as a resource; at run time the program hands it to the loader
    # (PEARL_SASS_CUBIN), which falls back to the compiled kernel if the driver rejects it.
    option(PEARL_EMBED_HAND_CUBIN "Embed kernels/gemm_sm89_hand.cubin in PearlMiner.exe" ON)
    set(_hand "${CMAKE_SOURCE_DIR}/kernels/gemm_sm89_hand")
    set(PEARL_HAND_CUBIN_RC "")
    if(PEARL_EMBED_HAND_CUBIN AND EXISTS "${_hand}.cubin")
      file(SHA256 "${_hand}.cubin" _hand_sha)
      file(READ "${_hand}.cubin.sha256" _hand_expect)
      string(SUBSTRING "${_hand_expect}" 0 64 _hand_expect)
      if(NOT _hand_sha STREQUAL _hand_expect)
        message(FATAL_ERROR "kernels/gemm_sm89_hand.cubin does not match kernels/gemm_sm89_hand.cubin.sha256")
      endif()
      file(STRINGS "${_hand}.info" _hand_src REGEX "^source_sha256=")
      string(REPLACE "source_sha256=" "" _hand_src "${_hand_src}")
      file(SHA256 "${CMAKE_SOURCE_DIR}/src/cuda/gpu_miner.cu" _src_sha)
      if(NOT _hand_src STREQUAL _src_sha)
        message(WARNING "kernels/gemm_sm89_hand.cubin was built from another revision of src/cuda/gpu_miner.cu: "
                        "regenerate it on the Linux GPU host (windows/export_hand_cubin.sh)")
      endif()
      set(PEARL_HAND_CUBIN_RC "104 RCDATA \"${_hand}.cubin\"\n105 RCDATA \"${_hand}.info\"")
      message(STATUS "Hand-SASS cubin embedded (sha256 ${_hand_sha})")
    endif()
    if(NOT EXISTS ${CMAKE_SOURCE_DIR}/assets/bridges.txt)
      message(FATAL_ERROR "assets/bridges.txt is missing: see assets/bridges.example.txt")
    endif()
    configure_file(windows/gui_win.rc.in ${CMAKE_BINARY_DIR}/gui_win.rc @ONLY)
    add_executable(PearlMiner WIN32 src/apps/gui_win.cpp src/gui/settings.cpp src/gui/gpu_monitor.cpp ${CMAKE_BINARY_DIR}/gui_win.rc)
    target_compile_options(PearlMiner PRIVATE /utf-8)
    target_link_libraries(PearlMiner pearl_engine comctl32 shell32 ole32 dwmapi uxtheme gdi32 advapi32)
    # The manifest comes from the .rc file, not from the linker.
    target_link_options(PearlMiner PRIVATE /MANIFEST:NO)
  else()
    # Linux program with its terminal dashboard (docs/LINUX.md). Files to embed, if given:
    # TOR_BUNDLE_DIR = unpacked Tor Expert Bundle for linux-x86_64 (tor, its three libraries,
    # lyrebird), assets/bridges.txt with it, and kernels/gemm_sm89_hand.cubin (PEARL_EMBED_HAND_CUBIN).
    # They are included with .incbin into a generated source (linux/embed.cpp.in) together with
    # their SHA-256, checked again when they are unpacked at run time.
    set(PEARL_EMBED_ASM "")
    set(PEARL_EMBED_TABLE "")
    set(_pearl_embed_files "")
    set(_pearl_embed_n 0)
    macro(pearl_embed name path mode)
      if(NOT EXISTS "${path}")
        message(FATAL_ERROR "file to embed not found: ${path}")
      endif()
      if("${path}" MATCHES "[\"\\\\]")
        message(FATAL_ERROR "file to embed has a quote or backslash in its path: ${path}")
      endif()
      file(SHA256 "${path}" _pearl_sha)
      string(APPEND PEARL_EMBED_ASM "PEARL_EMBED(pearl_embed_${_pearl_embed_n}, \"${path}\")\n")
      string(APPEND PEARL_EMBED_TABLE "    {\"${name}\", pearl_embed_${_pearl_embed_n}, pearl_embed_${_pearl_embed_n}_end, ${mode}, \"${_pearl_sha}\"},\n")
      list(APPEND _pearl_embed_files "${path}")
      math(EXPR _pearl_embed_n "${_pearl_embed_n} + 1")
    endmacro()
    if(TOR_BUNDLE_DIR)
      if(NOT EXISTS ${CMAKE_SOURCE_DIR}/assets/bridges.txt)
        message(FATAL_ERROR "assets/bridges.txt is missing: see assets/bridges.example.txt")
      endif()
      pearl_embed("tor/tor" "${TOR_BUNDLE_DIR}/tor/tor" 0700)
      foreach(_lib libcrypto.so.3 libssl.so.3 libevent-2.1.so.7)
        pearl_embed("tor/${_lib}" "${TOR_BUNDLE_DIR}/tor/${_lib}" 0700)
      endforeach()
      pearl_embed("tor/lyrebird" "${TOR_BUNDLE_DIR}/tor/pluggable_transports/lyrebird" 0700)
      pearl_embed("bridges.txt" "${CMAKE_SOURCE_DIR}/assets/bridges.txt" 0600)
      message(STATUS "Linux: Tor embedded from ${TOR_BUNDLE_DIR}")
    elseif(PEARL_DIST)
      message(FATAL_ERROR "PEARL_DIST: set TOR_BUNDLE_DIR to the unpacked Tor Expert Bundle for linux-x86_64")
    endif()
    option(PEARL_EMBED_HAND_CUBIN "Embed kernels/gemm_sm89_hand.cubin" ON)
    set(_hand "${CMAKE_SOURCE_DIR}/kernels/gemm_sm89_hand")
    if(PEARL_DIST AND PEARL_EMBED_HAND_CUBIN AND EXISTS "${_hand}.cubin")
      file(SHA256 "${_hand}.cubin" _hand_sha)
      file(READ "${_hand}.cubin.sha256" _hand_expect)
      string(SUBSTRING "${_hand_expect}" 0 64 _hand_expect)
      if(NOT _hand_sha STREQUAL _hand_expect)
        message(FATAL_ERROR "kernels/gemm_sm89_hand.cubin does not match kernels/gemm_sm89_hand.cubin.sha256")
      endif()
      file(STRINGS "${_hand}.info" _hand_src REGEX "^source_sha256=")
      string(REPLACE "source_sha256=" "" _hand_src "${_hand_src}")
      file(SHA256 "${CMAKE_SOURCE_DIR}/src/cuda/gpu_miner.cu" _src_sha)
      if(NOT _hand_src STREQUAL _src_sha)
        message(WARNING "kernels/gemm_sm89_hand.cubin was built from another revision of src/cuda/gpu_miner.cu: "
                        "regenerate it (windows/export_hand_cubin.sh)")
      endif()
      pearl_embed("gemm_sm89_hand.cubin" "${_hand}.cubin" 0600)
      pearl_embed("gemm_sm89_hand.info" "${_hand}.info" 0600)
      message(STATUS "Linux: hand-SASS cubin embedded (sha256 ${_hand_sha})")
    endif()
    configure_file(linux/embed.cpp.in ${CMAKE_BINARY_DIR}/pearl_embed.cpp @ONLY)
    set_source_files_properties(${CMAKE_BINARY_DIR}/pearl_embed.cpp PROPERTIES OBJECT_DEPENDS "${_pearl_embed_files}")

    add_executable(miner src/apps/miner.cpp src/gui/settings.cpp src/linux/config.cpp src/linux/session.cpp
                         src/linux/gpu_monitor_linux.cpp src/tui/term.cpp src/tui/dashboard.cpp ${CMAKE_BINARY_DIR}/pearl_embed.cpp)
    target_include_directories(miner PRIVATE ${CMAKE_SOURCE_DIR}/src/linux)
    target_compile_options(miner PRIVATE ${PEARL_WARNINGS})
    target_link_libraries(miner pearl_engine OpenSSL::Crypto Threads::Threads ${CMAKE_DL_LIBS})
    if(PEARL_DIST)
      set_target_properties(miner PROPERTIES OUTPUT_NAME "pearl-miner")
      target_link_options(miner PRIVATE -static-libstdc++ -static-libgcc -s)
    endif()
  endif()
else()
  message(STATUS "No CUDA compiler: only the CPU part is built.")
endif()
