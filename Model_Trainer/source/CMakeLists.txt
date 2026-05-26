cmake_minimum_required(VERSION 3.15)
project(EMNISTTrainer)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- Default to Release for maximum training speed ----
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(EMNISTTrainer
    main_threaded.cpp
)