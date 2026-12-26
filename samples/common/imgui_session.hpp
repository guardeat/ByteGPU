#pragma once

// ImGui context and GLFW input backend for the lifetime of a sample (link bytee_sample_imgui).

#include "sample_window.hpp"

#include <imgui.h>
#include <imgui_impl_glfw.h>

namespace bytee::samples {

class ImGuiSession {
public:
    explicit ImGuiSession(const SampleWindow& window) {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGui::GetIO().IniFilename = nullptr; // no imgui.ini next to the executable
        ImGui_ImplGlfw_InitForOther(window.glfw_window(), true);
    }
    ImGuiSession(const ImGuiSession&) = delete;
    ImGuiSession& operator=(const ImGuiSession&) = delete;
    ~ImGuiSession() {
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
    }
};

} // namespace bytee::samples
