# GLSL -> SPIR-V at build time, embedded into C++ as a constexpr array (no shader files needed at runtime).
#
#   bytee_add_shaders(my_target SOURCES shaders/triangle.vert shaders/solid.frag [NAMESPACE my_shaders] [INCLUDES directory...])
#   #include "triangle.vert.hpp"   ->   shaders::triangle_vert   (std::array<std::uint32_t, N>)
#
# Each target gets its own output folder. Pass a NAMESPACE (default: shaders) when targets that embed different
# shaders with the same file name are linked together (e.g. a library and an application), so the arrays don't
# collide.
#
# Stage from the extension (.vert, .frag, .comp). Debug builds embed debug info (-g). Engine shader headers are on the
# include path (`#include "bytee/bindless.glsl"`); includes are tracked through glslang depfiles, so editing an included
# file recompiles its users. INCLUDES adds directories to the include path, of shader headers that other libraries offer.
#
# Projects that use ByteGPU can call it too: source paths are relative to the calling CMakeLists.txt, ByteGPU's own files
# are found from here.

find_program(BYTEE_GLSLANG_VALIDATOR glslangValidator HINTS "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/Bin")

function(bytee_add_shaders target)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "NAMESPACE" "SOURCES;INCLUDES")
    if(NOT arg_NAMESPACE)
        set(arg_NAMESPACE shaders)
    endif()
    if(NOT BYTEE_GLSLANG_VALIDATOR)
        message(FATAL_ERROR "glslangValidator not found (install the Vulkan SDK, or glslang via Homebrew on macOS)")
    endif()

    set(bytegpu_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/..")
    set(embed_script "${bytegpu_dir}/cmake/bytee_embed_spirv.cmake")
    set(output_dir "${CMAKE_CURRENT_BINARY_DIR}/${target}_shaders")
    set(include_options "-I${bytegpu_dir}/shaders")
    foreach(directory IN LISTS arg_INCLUDES)
        get_filename_component(directory "${directory}" ABSOLUTE)
        list(APPEND include_options "-I${directory}")
    endforeach()
    foreach(source IN LISTS arg_SOURCES)
        get_filename_component(source_path "${source}" ABSOLUTE)
        get_filename_component(file_name "${source}" NAME)
        string(MAKE_C_IDENTIFIER "${file_name}" variable_name) # triangle.vert -> triangle_vert
        set(spirv "${output_dir}/${file_name}.spv")
        set(header "${output_dir}/${file_name}.hpp")
        set(depfile "${output_dir}/${file_name}.d")

        # Two commands, because a depfile only counts for the output it names: glslang writes "<file>.spv: <includes>".
        add_custom_command(
            OUTPUT "${spirv}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${output_dir}"
            COMMAND "${BYTEE_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 --quiet $<$<CONFIG:Debug>:-g>
                    ${include_options}
                    --depfile "${depfile}" -o "${spirv}" "${source_path}"
            DEPENDS "${source_path}"
            DEPFILE "${depfile}"
            COMMENT "Compiling shader ${file_name}"
            VERBATIM
            COMMAND_EXPAND_LISTS # the Debug-only "-g" must vanish in other configurations, not become an empty argument
        )
        add_custom_command(
            OUTPUT "${header}"
            COMMAND "${CMAKE_COMMAND}" -DINPUT=${spirv} -DOUTPUT=${header} -DNAME=${variable_name}
                    -DNAMESPACE=${arg_NAMESPACE}
                    -P "${embed_script}"
            DEPENDS "${spirv}" "${embed_script}"
            COMMENT "Embedding shader ${file_name}"
            VERBATIM
        )
        target_sources(${target} PRIVATE "${header}")
    endforeach()
    target_include_directories(${target} PRIVATE "${output_dir}")
endfunction()
