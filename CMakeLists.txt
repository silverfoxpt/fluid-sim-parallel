cmake_minimum_required(VERSION 3.16)

project(fluidparallel LANGUAGES CXX)

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(netCDF REQUIRED)

add_executable(fluidparallel 
    main.cpp
    dynamics/VectorField.cpp
    dynamics/ValueField.cpp
    dynamics/Subgrid.cpp
    dynamics/FluidSolver.cpp
    dynamics/GridHistory.cpp
    dynamics/FullGridHistory.cpp
    dynamics/NetCDFHelper.cpp    
)

target_include_directories(fluidparallel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/dynamics
)

target_link_libraries(fluidparallel PRIVATE MPI::MPI_CXX netcdf netcdf_c++4)