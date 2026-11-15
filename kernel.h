#pragma once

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

std::vector<float> integrate_beams_gpu(GridSpec grid, const std::vector<BeamInput>& beams, float &kernel_ms);
