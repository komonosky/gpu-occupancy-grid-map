#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include "point2d.h"

struct GridSpec {
    std::uint32_t width, height;
    double resolution;
    Point2D origin;
};

struct BeamInput {
    Point2D start;
    double dx, dy;
    double range;
    bool hit;
};

struct GpuWorkspace;

GpuWorkspace* create_gpu_workspace(GridSpec grid, std::size_t beam_capacity);
void destroy_gpu_workspace(GpuWorkspace* workspace);

std::vector<float> integrate_beams_gpu(GpuWorkspace& workspace, const std::vector<BeamInput>& beams, float &kernel_ms);
