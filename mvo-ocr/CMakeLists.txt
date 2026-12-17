cmake_minimum_required(VERSION 3.22)
project(mvo-ocr VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
# Dépendances statiques construites par scripts/build_deps.py (CMAKE_PREFIX_PATH=<build>/prefix).
find_package(Threads REQUIRED)
find_package(ncnn CONFIG REQUIRED)
find_package(Tesseract CONFIG REQUIRED)
set(MVO_OCR_DATA_DIR "" CACHE PATH "Données du paquet (scripts/fetch_models.py) pour les tests natifs")

file(READ ${CMAKE_CURRENT_SOURCE_DIR}/dependencies.json MVO_OCR_DEPENDENCIES)
foreach(dependency ncnn tesseract leptonica)
  string(JSON tag GET "${MVO_OCR_DEPENDENCIES}" sources ${dependency} tag)
  string(TOUPPER ${dependency} upper)
  set(MVO_OCR_${upper}_TAG ${tag})
endforeach()

add_library(mvo_ocr SHARED src/engine.cpp src/ctc_model.cpp src/tess_model.cpp src/files.cpp src/json.cpp)
target_include_directories(mvo_ocr PRIVATE include src ${Tesseract_INCLUDE_DIRS} ${Leptonica_INCLUDE_DIRS})
target_compile_definitions(mvo_ocr PRIVATE MVO_OCR_VERSION="${PROJECT_VERSION}"
    MVO_OCR_NCNN_VERSION="${MVO_OCR_NCNN_TAG}" MVO_OCR_TESSERACT_VERSION="${MVO_OCR_TESSERACT_TAG}"
    MVO_OCR_LEPTONICA_VERSION="${MVO_OCR_LEPTONICA_TAG}")
target_link_libraries(mvo_ocr PRIVATE ncnn Tesseract::libtesseract Threads::Threads)
set_target_properties(mvo_ocr PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
if(MSVC)
  target_compile_options(mvo_ocr PRIVATE /W4)
else()
  target_compile_options(mvo_ocr PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(WIN32)
  set_target_properties(mvo_ocr PROPERTIES PREFIX "")
endif()
if(UNIX AND NOT APPLE)
  target_link_options(mvo_ocr PRIVATE "-Wl,--exclude-libs,ALL" "-Wl,--as-needed" "-Wl,--no-undefined"
      "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/exports.map")
endif()
if(MINGW)
  # Runtimes GCC et winpthreads inclus : aucune DLL MinGW à installer.
  target_link_options(mvo_ocr PRIVATE -static -Wl,--exclude-libs,ALL)
endif()
if(NOT MSVC AND NOT APPLE)
  # Runtimes GCC liés ; symboles et débogage des archives statiques retirés en Release.
  target_link_options(mvo_ocr PRIVATE -static-libgcc -static-libstdc++ $<$<CONFIG:Release>:-s>)
endif()
if(APPLE)
  target_link_options(mvo_ocr PRIVATE "-Wl,-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/src/exports.macos"
      $<$<CONFIG:Release>:-Wl,-S,-x>)
endif()
install(TARGETS mvo_ocr LIBRARY DESTINATION . RUNTIME DESTINATION .)

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME ocr_engine COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_engine.py
      $<TARGET_FILE:mvo_ocr> ${MVO_OCR_DATA_DIR})
  add_test(NAME ocr_notices COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_notices.py
      --sources)
endif()
