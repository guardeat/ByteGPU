# bytee::gpu_graph — passes declare resource use; the graph orders them, places barriers and owns transients.

add_library(bytee_gpu_graph ${BYTEE_LIBRARY_TYPE}
    src/graph_compiler.cpp
    src/graphviz.cpp
    src/pass_timer.cpp
    src/render_graph.cpp
)
add_library(bytee::gpu_graph ALIAS bytee_gpu_graph)

target_include_directories(bytee_gpu_graph
    PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(bytee_gpu_graph PUBLIC bytee::gpu)

bytee_configure_library(bytee_gpu_graph GPU_GRAPH)
