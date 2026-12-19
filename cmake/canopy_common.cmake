# Shared by every canopy package. Include once, near the top:
#
#   include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/canopy_common.cmake)
#
#   canopy_target_defaults(<target>)   include dir, C++20, warnings
#   canopy_add_lint_tests()            inside if(BUILD_TESTING); clang-format, clang-tidy, ruff
#
# -DCANOPY_SANITIZE=address,undefined (or thread) builds every canopy target, and what links it,
# with those sanitizers; empty, the default, builds without.
#
# A missing tool warns and skips its test rather than failing configure, unless
# -DCANOPY_REQUIRE_LINTERS=ON, as in CI.

set(CANOPY_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")

# Only when the caller named none; an explicit choice always wins.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

set(CANOPY_PYTHON_DIRS test launch scripts bench ${PROJECT_NAME})
set(CANOPY_SANITIZE "" CACHE STRING "Sanitizers, as -fsanitize= takes them; empty for none")
option(CANOPY_REQUIRE_LINTERS "Fail instead of skipping a lint test whose tool is missing" OFF)
# What the clang_tidy tests run as clang-tidy: empty for clang-tidy itself, or a wrapper such as
# CI's result cache, which skips a file whose preprocessed source and options are unchanged.
set(CANOPY_CLANG_TIDY_BINARY "" CACHE STRING "clang-tidy, or a wrapper, for the clang_tidy tests")

function(canopy_target_defaults target)
  target_include_directories(${target} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  )
  target_compile_features(${target} PUBLIC cxx_std_20)
  if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(${target} PRIVATE -Wall -Wextra)
  endif()
  if(CANOPY_SANITIZE)
    # Public, so tests and nodes that link the target are built and linked the same way.
    target_compile_options(${target} PUBLIC -fsanitize=${CANOPY_SANITIZE} -fno-omit-frame-pointer)
    target_link_options(${target} PUBLIC -fsanitize=${CANOPY_SANITIZE})
  endif()
endfunction()

# Leaves out the lint test `test` for `reason`, or fails where the linters are required.
function(_canopy_skip_lint test reason)
  if(CANOPY_REQUIRE_LINTERS)
    message(FATAL_ERROR "${reason}; ${test} cannot run")
  endif()
  message(WARNING "${reason}; skipping ${test}")
endfunction()

function(_canopy_add_clang_format_test)
  file(GLOB_RECURSE _sources
    "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/test/*.cpp"
  )
  if(NOT _sources)
    return()
  endif()

  find_program(CLANG_FORMAT_EXECUTABLE clang-format)
  set(_config "${CANOPY_ROOT}/.clang-format")
  if(NOT CLANG_FORMAT_EXECUTABLE OR NOT EXISTS "${_config}")
    _canopy_skip_lint(clang_format_check_${PROJECT_NAME} "clang-format or ${_config} not found")
    return()
  endif()

  add_test(
    NAME clang_format_check_${PROJECT_NAME}
    COMMAND ${CLANG_FORMAT_EXECUTABLE} --style=file:${_config} --dry-run --Werror ${_sources}
  )
endfunction()

function(_canopy_add_clang_tidy_test)
  file(GLOB_RECURSE _sources "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
  if(NOT _sources)
    return()
  endif()

  find_program(RUN_CLANG_TIDY_EXECUTABLE NAMES run-clang-tidy run-clang-tidy-18 run-clang-tidy-14)
  set(_config "${CANOPY_ROOT}/.clang-tidy")
  if(NOT RUN_CLANG_TIDY_EXECUTABLE OR NOT EXISTS "${_config}" OR NOT CMAKE_EXPORT_COMPILE_COMMANDS)
    _canopy_skip_lint(clang_tidy_check_${PROJECT_NAME}
      "run-clang-tidy, ${_config} or compile commands missing")
    return()
  endif()

  # clang alone picks the newest GCC directory, which may lack its C++ library or be newer than
  # clang can parse: give it the headers of the GCC that compiles the code.
  set(_gcc_args)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    string(REGEX MATCH "^[0-9]+" _gcc_major "${CMAKE_CXX_COMPILER_VERSION}")
    set(_gcc_dir "/usr/lib/gcc/${CMAKE_LIBRARY_ARCHITECTURE}/${_gcc_major}")
    if(IS_DIRECTORY "${_gcc_dir}")
      set(_gcc_args "-extra-arg=--gcc-install-dir=${_gcc_dir}")
    endif()
  endif()

  # Labelled so `--ctest-args -LE clang_tidy` skips it for a fast local loop. CI runs it. Only the
  # package's own files: the compile database also lists gtest's and gmock's sources.
  set(_binary)
  if(CANOPY_CLANG_TIDY_BINARY)
    set(_binary -clang-tidy-binary ${CANOPY_CLANG_TIDY_BINARY})
  endif()
  add_test(
    NAME clang_tidy_check_${PROJECT_NAME}
    COMMAND ${RUN_CLANG_TIDY_EXECUTABLE} -p ${CMAKE_BINARY_DIR} -quiet -j 4 ${_binary} ${_gcc_args}
            "^${CMAKE_CURRENT_SOURCE_DIR}/"
  )
  # Four jobs keep memory in bounds: canopy then takes over half an hour on a 4-core CI runner when
  # nothing is cached, or a header most files include has changed.
  set_tests_properties(clang_tidy_check_${PROJECT_NAME} PROPERTIES LABELS clang_tidy TIMEOUT 3600)
endfunction()

function(_canopy_add_ruff_test)
  set(_targets "")
  foreach(_dir IN LISTS CANOPY_PYTHON_DIRS)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_dir}")
      list(APPEND _targets "${CMAKE_CURRENT_SOURCE_DIR}/${_dir}")
    endif()
  endforeach()

  # ruff skips extensionless files, and an installed script has no .py, so name the Python
  # ones. By shebang, because scripts/ also holds shell.
  file(GLOB _scripts "${CMAKE_CURRENT_SOURCE_DIR}/scripts/*")
  foreach(_script IN LISTS _scripts)
    get_filename_component(_name "${_script}" NAME)
    if(_name MATCHES "\\." OR IS_DIRECTORY "${_script}")
      continue()
    endif()
    file(READ "${_script}" _shebang LIMIT 32)
    if(_shebang MATCHES "^#![^\n]*python")
      list(APPEND _targets "${_script}")
    endif()
  endforeach()

  if(NOT _targets)
    return()
  endif()

  find_program(RUFF_EXECUTABLE ruff)
  set(_config "${CANOPY_ROOT}/ruff.toml")
  if(NOT RUFF_EXECUTABLE OR NOT EXISTS "${_config}")
    _canopy_skip_lint(ruff_check_${PROJECT_NAME} "ruff or ${_config} not found")
    return()
  endif()

  add_test(
    NAME ruff_check_${PROJECT_NAME}
    COMMAND ${RUFF_EXECUTABLE} check --config ${_config} ${_targets}
  )
  add_test(
    NAME ruff_format_${PROJECT_NAME}
    COMMAND ${RUFF_EXECUTABLE} format --check --config ${_config} ${_targets}
  )
  # From the build dir, ruff.toml's relative src= would not resolve and isort finds nothing.
  set_tests_properties(ruff_check_${PROJECT_NAME} ruff_format_${PROJECT_NAME} PROPERTIES
    WORKING_DIRECTORY "${CANOPY_ROOT}")
endfunction()

function(canopy_add_lint_tests)
  _canopy_add_clang_format_test()
  _canopy_add_clang_tidy_test()
  _canopy_add_ruff_test()
endfunction()
