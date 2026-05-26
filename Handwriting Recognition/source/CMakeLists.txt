cmake_minimum_required(VERSION 3.20)
project(WebNN)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)

FetchContent_Declare(
    webview
    GIT_REPOSITORY https://github.com/webview/webview.git
    GIT_TAG master
)

FetchContent_MakeAvailable(webview)

add_executable(WebNN
    main.cpp
)

target_link_libraries(WebNN PRIVATE webview::core)

# Copy UI folder next to exe
add_custom_command(TARGET WebNN POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    ${CMAKE_SOURCE_DIR}/ui
    $<TARGET_FILE_DIR:WebNN>/ui
)

# Copy model next to exe
add_custom_command(TARGET WebNN POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_SOURCE_DIR}/emnist_model.nn
    $<TARGET_FILE_DIR:WebNN>/emnist_model.nn
)