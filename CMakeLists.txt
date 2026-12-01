cmake_minimum_required(VERSION 3.18)

project(PocketRegister LANGUAGES CXX)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)

pybind11_add_module(
    _core
    MODULE
    NO_EXTRAS
    src/module.cpp
    src/pocketregister/bindings.cpp
    src/pocketregister/batch_bindings.cpp
    src/pocketregister/cloud.cpp
    src/pocketregister/alignment.cpp
    src/pocketregister/assignment.cpp
    src/pocketregister/landscape_certification.cpp
    src/pocketregister/objective.cpp
    src/pocketregister/rigid_fit.cpp
    src/pocketregister/rmsd_search.cpp
    src/pocketregister/solver.cpp
    src/pocketregister/tm_alignment_search.cpp
    src/pocketregister/transport.cpp
)

target_compile_features(_core PRIVATE cxx_std_20)
set_target_properties(
    _core
    PROPERTIES
        CXX_EXTENSIONS OFF
        INSTALL_REMOVE_ENVIRONMENT_RPATH ON
        INSTALL_RPATH ""
        INSTALL_RPATH_USE_LINK_PATH OFF
)
target_include_directories(_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(_core PRIVATE OpenMP::OpenMP_CXX)

install(
    TARGETS _core
    LIBRARY DESTINATION pocketregister
    RUNTIME DESTINATION pocketregister
    ARCHIVE DESTINATION pocketregister
)

if(UNIX AND NOT APPLE)
    install(CODE [[
        file(
            RPATH_REMOVE
            FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/pocketregister/$<TARGET_FILE_NAME:_core>"
        )
    ]])
endif()
