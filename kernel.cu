#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "kernel.h"

struct GpuWorkspace {
    GridSpec grid;
    std::size_t beam_capacity;
    float* device_scores;
    BeamInput* device_beams;
    cudaEvent_t start, stop;
};

void check(cudaError_t status) 
{
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

GpuWorkspace* create_gpu_workspace(GridSpec grid, std::size_t beam_capacity)
{
    if (grid.width == 0 || grid.height == 0 ||
        !std::isfinite(grid.resolution) || grid.resolution <= 0.0 ||
        !std::isfinite(grid.origin.x) || !std::isfinite(grid.origin.y)) {
        throw std::invalid_argument("Invalid grid dimensions or geometry.");
    }

    auto *ws = new GpuWorkspace{};
    ws->grid = grid;
    ws->beam_capacity = beam_capacity;

    const std::size_t cell_count = static_cast<std::size_t>(grid.width) * grid.height;
    check(cudaMalloc(&ws->device_scores, cell_count * sizeof(float)));

    if (beam_capacity > 0) {
        check(cudaMalloc(&ws->device_beams, beam_capacity * sizeof(BeamInput)));
    }

    check(cudaEventCreate(&ws->start));
    check(cudaEventCreate(&ws->stop));
    return ws;
}

void destroy_gpu_workspace(GpuWorkspace* ws)
{
    check(cudaEventDestroy(ws->start));
    check(cudaEventDestroy(ws->stop));
    if (ws->device_beams) {
        check(cudaFree(ws->device_beams));
    }
    check(cudaFree(ws->device_scores));
    delete ws;
}

__device__ bool world_to_grid(double wx, double wy, uint32_t &gx, uint32_t &gy, GridSpec grid)
{
    const double cell_x = (wx - grid.origin.x) / grid.resolution;
    const double cell_y = (wy - grid.origin.y) / grid.resolution;

    // Check both bounds before converting to unsigned cell coordinates.
    if (!(cell_x >= 0.0 && cell_x < grid.width &&
          cell_y >= 0.0 && cell_y < grid.height)) {
        return false;
    }

    gx = static_cast<std::uint32_t>(cell_x);
    gy = static_cast<std::uint32_t>(cell_y);
    return true;
}

__device__ std::size_t grid_index(std::uint32_t gx, std::uint32_t gy, std::uint32_t width)
{
    return static_cast<std::size_t>(gy) * width + gx;
}

// This first version processes one beam, launched with <<<1, 1>>>.
__global__ void integrate_beams_kernel(GridSpec grid, const BeamInput* beams, std::size_t beam_count, float* scores) 
{
    constexpr float HIT_UPDATE = 0.85f;
    constexpr float FREE_UPDATE = -0.40f;

    const std::size_t beam_id = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (beam_id >= beam_count) {
        return;
    }

    const BeamInput beam = beams[beam_id];

    const double step = grid.resolution * 0.1;

    const double endpoint_x = beam.start.x + beam.range * beam.dx;
    const double endpoint_y = beam.start.y + beam.range * beam.dy;
    std::uint32_t end_gx = 0, end_gy = 0;
    const bool endpoint_inside =
        world_to_grid(endpoint_x, endpoint_y, end_gx, end_gy, grid);

    const std::size_t cell_count =
        static_cast<std::size_t>(grid.width) * grid.height;
    std::size_t previous_index = cell_count;
    double t = 0.0;

    while (true) {
        const double x = beam.start.x + t * beam.dx;
        const double y = beam.start.y + t * beam.dy;
        std::uint32_t gx, gy;
        if (!world_to_grid(x, y, gx, gy, grid)) {
            return;
        }

        const std::size_t index = grid_index(gx, gy, grid.width);

        // Endpoint cells receive only occupied evidence from this beam.
        if (beam.hit && endpoint_inside && gx == end_gx && gy == end_gy) {
            atomicAdd(&scores[index], HIT_UPDATE);
            return;
        }

        // Several distance samples may belong to the same cell.
        if (index != previous_index) {
            atomicAdd(&scores[index], FREE_UPDATE);
            previous_index = index;
        }

        if (t >= beam.range) {
            return;
        }
        t = fmin(t + step, beam.range);
    }
}

__global__ void dda_integrate_beams_kernel(GridSpec grid, const BeamInput* beams, std::size_t beam_count, float* scores) {
    constexpr float HIT_UPDATE = 0.85f;
    constexpr float FREE_UPDATE = -0.40f;

    const std::size_t beam_id = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (beam_id >= beam_count) {
        return;
    }

    const BeamInput beam = beams[beam_id];

    if (beam.dx == 0.0 && beam.dy == 0.0) {
        return;
    }

    std::uint32_t start_gx, start_gy;
            if (!world_to_grid(beam.start.x, beam.start.y, start_gx, start_gy, grid)) {
                return;  // The current project's robot always starts inside the grid.
            }

    int gx = static_cast<int>(start_gx);
    int gy = static_cast<int>(start_gy);
    const int step_x = (beam.dx > 0.0) - (beam.dx < 0.0);
    const int step_y = (beam.dy > 0.0) - (beam.dy < 0.0);

    const double endpoint_x = beam.start.x + beam.range * beam.dx;
    const double endpoint_y = beam.start.y + beam.range * beam.dy;
    std::uint32_t end_gx = 0, end_gy = 0;
    const bool endpoint_inside =
        world_to_grid(endpoint_x, endpoint_y, end_gx, end_gy, grid);

    const double infinity = INFINITY;
    double t_max_x = infinity, t_max_y = infinity;
    double t_delta_x = infinity, t_delta_y = infinity;

    if (step_x != 0) {
        const double boundary_x =
            grid.origin.x + (gx + (step_x > 0 ? 1 : 0)) * grid.resolution;
        t_max_x = (boundary_x - beam.start.x) / beam.dx;
        t_delta_x = grid.resolution / std::abs(beam.dx);
        if (t_max_x < 0.0) t_max_x = 0.0;
    }
    if (step_y != 0) {
        const double boundary_y =
            grid.origin.y + (gy + (step_y > 0 ? 1 : 0)) * grid.resolution;
        t_max_y = (boundary_y - beam.start.y) / beam.dy;
        t_delta_y = grid.resolution / std::abs(beam.dy);
        if (t_max_y < 0.0) t_max_y = 0.0;
    }

    double t_enter = 0.0;

    while (gx >= 0 && gy >= 0 &&
        gx < static_cast<int>(grid.width) && gy < static_cast<int>(grid.height)) {
        const std::size_t index = grid_index(
            static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(gy), grid.width);

        // Never apply free evidence to this beam's occupied endpoint cell.
        if (beam.hit && endpoint_inside &&
            gx == static_cast<int>(end_gx) && gy == static_cast<int>(end_gy)) {
            break;
        }

        const double t_next = fmin(t_max_x, t_max_y);
        const double t_exit = fmin(t_next, beam.range);
        if (t_exit > t_enter) {
            atomicAdd(&scores[index], FREE_UPDATE);
        }

        if (t_next >= beam.range) {
            break;
        }

        // Decide both crossings before modifying either distance.
        const bool cross_x = t_max_x <= t_max_y;
        const bool cross_y = t_max_y <= t_max_x;
        if (cross_x) {
            gx += step_x;
            t_max_x += t_delta_x;
        }
        if (cross_y) {
            gy += step_y;
            t_max_y += t_delta_y;
        }
        t_enter = t_next;
    }

    if (beam.hit && endpoint_inside) {
        const std::size_t index = grid_index(end_gx, end_gy, grid.width);
        atomicAdd(&scores[index], HIT_UPDATE);
    }
}

std::vector<float> integrate_beams_gpu(GpuWorkspace& workspace, const std::vector<BeamInput>& beams, float &kernel_ms)
{   
    if (beams.size() > workspace.beam_capacity) {
        throw std::invalid_argument("Beam batch exceeds workspace capacity.");
    }
    // Validate each beam before allocating GPU memory.
    for (const BeamInput& beam : beams) {
        if (!std::isfinite(beam.start.x) ||
            !std::isfinite(beam.start.y) ||
            !std::isfinite(beam.dx) || !std::isfinite(beam.dy) ||
            !std::isfinite(beam.range) || beam.range < 0.0) {
            throw std::invalid_argument(
                "Beam geometry must be finite and range nonnegative."
            );
        }
    }

    std::vector<float> scores(
        static_cast<std::size_t>(workspace.grid.width) * workspace.grid.height, 0.0f
    );

    // An empty batch produces an unchanged, zero-evidence map
    if (beams.empty()) {
        return scores;
    }

    const std::size_t score_bytes = scores.size() * sizeof(float);
    const std::size_t beam_bytes = beams.size() * sizeof(BeamInput);

    // Allocate and zero the evidence grid once for this batch
    check(cudaMemset(workspace.device_scores, 0, score_bytes));

    // Allocate memory for the beams array and copy the beams into it
    check(cudaMemcpy(workspace.device_beams, beams.data(), beam_bytes, cudaMemcpyHostToDevice));

    // Launch one thread per beam, rounding up to whole blocks
    constexpr int threads_per_block = 128;
    const int block_count = static_cast<int>((beams.size() + threads_per_block - 1) / threads_per_block);

    check(cudaEventRecord(workspace.start));

    dda_integrate_beams_kernel<<<block_count, threads_per_block>>>(workspace.grid, workspace.device_beams, beams.size(), workspace.device_scores);

    check(cudaGetLastError());
    check(cudaEventRecord(workspace.stop));
    check(cudaDeviceSynchronize());

    check(cudaEventElapsedTime(&kernel_ms, workspace.start, workspace.stop));

    // Retrieve the accumulated evidence
    check(cudaMemcpy(scores.data(), workspace.device_scores, score_bytes, cudaMemcpyDeviceToHost));

    return scores;
}