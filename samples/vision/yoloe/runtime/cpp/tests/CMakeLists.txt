cmake_minimum_required(VERSION 3.16)
project(yoloe_native_tests LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(YOLOE_TEST_OPENCV "Build real OpenCV image/mask tests" OFF)
option(YOLOE_SANITIZERS "Instrument test code with ASan and UBSan" ON)
get_filename_component(YOLO_CPP "${CMAKE_CURRENT_SOURCE_DIR}/../../../../ultralytics_yolo/runtime/cpp" ABSOLUTE)
get_filename_component(RDK_SHARED_CPP "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../utils/c_utils" ABSOLUTE)
find_package(Threads REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
# Host-testable model core. Geometry/decode tests live in the same model
# translation unit as the OpenCV-backed preparation code, so they link the
# core library (and therefore OpenCV) like every other consumer.
if(NOT TARGET yoloe_core)
  add_library(yoloe_core STATIC ../src/detect.cpp "${RDK_SHARED_CPP}/platform_identity.cc")
  target_include_directories(yoloe_core PUBLIC ../inc "${YOLO_CPP}/inc" "${RDK_SHARED_CPP}" ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(yoloe_core PUBLIC ${OpenCV_LIBS})
endif()
enable_testing()
add_executable(test_instances test_instances.cc)
target_link_libraries(test_instances PRIVATE yoloe_core Threads::Threads)
add_test(NAME instances COMMAND test_instances)
foreach(name float_heads e11_decode e26_decode geometry)
  add_executable(test_${name} test_${name}.cc)
  target_link_libraries(test_${name} PRIVATE yoloe_core)
  add_test(NAME ${name} COMMAND test_${name})
endforeach()
add_executable(test_preflight test_preflight.cc)
target_include_directories(test_preflight PRIVATE "${RDK_SHARED_CPP}")
target_link_libraries(test_preflight PRIVATE yoloe_core)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/preflight-model" "abc")
add_test(NAME preflight COMMAND test_preflight "${CMAKE_CURRENT_BINARY_DIR}/preflight-model" "${CMAKE_CURRENT_SOURCE_DIR}/../../../test_data/classes.names" "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
add_executable(identity_probe identity_probe.cc)
target_include_directories(identity_probe PRIVATE "${RDK_SHARED_CPP}")
if(YOLOE_TEST_OPENCV)
  add_executable(test_image_ops test_image_ops.cc)
  target_include_directories(test_image_ops PRIVATE ../inc ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(test_image_ops PRIVATE yoloe_core)
  add_test(NAME image_ops COMMAND test_image_ops)
  add_executable(test_pipeline test_pipeline.cc)
  target_link_libraries(test_pipeline PRIVATE yoloe_core)
  add_test(NAME pipeline COMMAND test_pipeline)
  add_executable(input_probe input_probe.cc)
  target_link_libraries(input_probe PRIVATE yoloe_core)

  foreach(stack x5 ucp)
    # Production model TU with the DNN adapter enabled, linked against the
    # shared ultralytics_yolo backend and the fake stack doubles; the test
    # provides the SDK entry points and a tensor-aware inference fixture.
    add_executable(test_sdk_runner_${stack} test_sdk_runner.cc ../src/detect.cpp "${YOLO_CPP}/src/backend.cpp" "${RDK_SHARED_CPP}/platform_identity.cc")
    target_include_directories(test_sdk_runner_${stack} BEFORE PRIVATE "${YOLO_CPP}/test/fake_dnn_io/${stack}")
    target_include_directories(test_sdk_runner_${stack} PRIVATE ../inc "${YOLO_CPP}/inc" "${RDK_SHARED_CPP}" ${OpenCV_INCLUDE_DIRS})
    target_compile_definitions(test_sdk_runner_${stack} PRIVATE TEST_TENSOR_AWARE_INFER=1 YOLOE_HAS_SDK=1)
    target_link_libraries(test_sdk_runner_${stack} PRIVATE ${OpenCV_LIBS})
    add_test(NAME sdk_runner_${stack} COMMAND test_sdk_runner_${stack} "${CMAKE_CURRENT_BINARY_DIR}/fixture-${stack}.model")
  endforeach()
  add_executable(test_cli_io test_cli_io.cc ../src/cli.cpp)
  target_include_directories(test_cli_io PRIVATE "${RDK_SHARED_CPP}")
  target_link_libraries(test_cli_io PRIVATE yoloe_core)
  target_compile_definitions(test_cli_io PRIVATE YOLOE_HOST_FIXTURE=1)
  # The test creates a fresh result directory; use a per-run wrapper to retain
  # its output only in explicit evidence runs.
  add_test(NAME cli_io COMMAND ${CMAKE_COMMAND}
    -DTEST_BINARY=$<TARGET_FILE:test_cli_io>
    -DTEST_OUTPUT=${CMAKE_CURRENT_BINARY_DIR}/cli-io-result
    -DTEST_LABELS=${CMAKE_CURRENT_SOURCE_DIR}/../../../test_data/classes.names
    -P ${CMAKE_CURRENT_SOURCE_DIR}/run_cli_io.cmake)
  # cli_fixture_runner.cpp replaces SdkRunner and the local identity reader at
  # link time; its definitions satisfy the references from the model core
  # before the archive would pull the real ones.
  add_executable(yoloe_cli_fixture ../src/main.cpp ../src/cli.cpp cli_fixture_runner.cpp)
  target_include_directories(yoloe_cli_fixture PRIVATE "${RDK_SHARED_CPP}")
  target_compile_definitions(yoloe_cli_fixture PRIVATE YOLOE_HOST_FIXTURE=1)
  target_link_libraries(yoloe_cli_fixture PRIVATE yoloe_core Threads::Threads)
  add_test(NAME cli_fixture_help COMMAND yoloe_cli_fixture --help)
  add_executable(mask_probe mask_probe.cc)
  target_include_directories(mask_probe PRIVATE ../inc ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(mask_probe PRIVATE yoloe_core ${OpenCV_LIBS})
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME x5_probability_masks COMMAND "${Python3_EXECUTABLE}"
           "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test_x5_masks.py"
           $<TARGET_FILE:mask_probe>)
endif()
# OpenCV core loads TBB even in the geometry and preflight tests. On macOS
# ASan needs a direct dependency for safe TBB teardown at process exit.
if(YOLOE_SANITIZERS AND APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  find_package(TBB CONFIG REQUIRED)
  target_link_libraries(yoloe_core PUBLIC TBB::tbb)
  if(YOLOE_TEST_OPENCV)
    foreach(tgt test_sdk_runner_x5 test_sdk_runner_ucp test_cli_io)
      target_link_libraries(${tgt} PRIVATE TBB::tbb)
    endforeach()
  endif()
endif()
get_property(test_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(target IN LISTS test_targets)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Werror)
  if(YOLOE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(${target} PRIVATE -fsanitize=address,undefined)
  endif()
endforeach()
