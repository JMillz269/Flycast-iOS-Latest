# Native Metal renderer (no Vulkan / SPIR-V / SPIRV-Cross / glslang involved).
# Shaders are hand-written MSL, see metal_shaders.h
target_sources(${PROJECT_NAME} PRIVATE
        metal_context.h
        metal_context.mm
        metal_driver.h
        metal_driver.mm
        metal_rhi.h
        metal_rhi.mm
        metal_renderer.cpp
        metal_shaders.h
        "${IMGUI_BACKENDS_DIR}/imgui_impl_metal.h"
        "${IMGUI_BACKENDS_DIR}/imgui_impl_metal.mm")
target_compile_definitions(${PROJECT_NAME} PRIVATE USE_METAL)
set_source_files_properties(
        metal_context.mm metal_driver.mm metal_rhi.mm
        "${IMGUI_BACKENDS_DIR}/imgui_impl_metal.mm"
        PROPERTIES COMPILE_FLAGS "-fobjc-arc")
