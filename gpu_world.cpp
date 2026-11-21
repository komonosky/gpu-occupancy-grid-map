#include <iostream>
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <limits>
#include <chrono>

#include "point2d.h"
#include "kernel.h"

struct Pose2D {
    Point2D position;
    double heading;
};

struct LidarReading {
    double range;   // meters
    bool hit;
};

struct RecordedScan {
    Pose2D pose;
    std::vector<LidarReading> readings;
};

enum CellState : int8_t {
    FREE = 0,
    OCCUPIED = 100,
    UNKNOWN = -1
};

class OccupancyGrid2D {
    private:
        uint32_t width_;                // Number of cells along X axis
        uint32_t height_;               // Number of cells along Y axis
        double resolution_;             // Size of each cell in meters
        Point2D origin_;                // World coordinates (meters)of the bottom left corner of cell (0,0)
        std::vector<int8_t> data_;      // Flattened row-major grid storage
        std::vector<float> log_odds_;

        static constexpr float HIT_UPDATE = 0.85f;
        static constexpr float FREE_UPDATE = -0.40f;

    public:
        OccupancyGrid2D(uint32_t width, uint32_t height, double resolution, Point2D origin)
            : width_(width), height_(height), resolution_(resolution), origin_(origin) {
            // Initialize the map entirely as unknown
            data_.resize(width_ * height_, CellState::UNKNOWN);
            log_odds_.assign(data_.size(), 0.0f);
        }

        // Convert world position (meters) to 1D data array index
        bool worldToGrid(double wx, double wy, uint32_t &gx, uint32_t &gy) const {
            if (wx < origin_.x || wy < origin_.y) return false;

            gx = static_cast<uint32_t>((wx - origin_.x) / resolution_);
            gy = static_cast<uint32_t>((wy - origin_.y) / resolution_);

            return (gx < width_ && gy < height_);
        }

        // Row-major index formula: index = (gy * width) + gx
        inline size_t getIndex(uint32_t gx, uint32_t gy) const {
            return static_cast<size_t>(gy) * width_ + gx;
        }

        // Set cell state via grid indices
        bool setCellState(uint32_t gx, uint32_t gy, int8_t state) {
            if (gx >= width_ || gy >= height_) return false;
            data_[getIndex(gx, gy)] = state;
            return true;
        }

        // Set cell state via world coordinates (meters)
        bool setCellStateByWorld(double wx, double wy, int8_t state) {
            uint32_t gx, gy;
            if (!worldToGrid(wx, wy, gx, gy)) return false; // Out of bounds
            data_[getIndex(gx, gy)] = state;
            return true;
        }

        // Get cell state via world coordinates
        int8_t getCellStateByWorld(double wx, double wy) const {
            uint32_t gx, gy;
            if (!worldToGrid(wx, wy, gx, gy)) return CellState::UNKNOWN;
            return data_[getIndex(gx, gy)];
        }

        // Print ASCII representation to console for quick verification
        void visualize() const {
            for (int32_t y = height_ - 1; y >= 0; --y) { // Start from top row down to 0
                for (uint32_t x = 0; x < width_; ++x) {
                    int8_t val = data_[getIndex(x, y)];
                    if (val == CellState::OCCUPIED) std::cout << "# ";
                    else if (val == CellState::FREE) std::cout << ". ";
                    else std::cout << "? ";
                }
                std::cout << "\n";
            }
        }

        LidarReading trace_beam(const Pose2D &robot, double beam_angle, double max_range) const {
            // Assumes positive resolution and a finite, non-negative max_range
            double step = resolution_ * 0.1;
            double angle = robot.heading + beam_angle;  // All angles in radians
            double dx = std::cos(angle);
            double dy = std::sin(angle);

            double t = 0.0;

            while (true) {
                const double x = robot.position.x + t * dx;
                const double y = robot.position.y + t * dy;

                uint32_t gx, gy;

                // Stop if the sampled position leaves the world
                if (!worldToGrid(x, y, gx, gy)) {
                    return {t, false};
                }

                // gx and gy are already checked and converted
                if (data_[getIndex(gx, gy)] == CellState::OCCUPIED) {
                    return {t, true};
                }

                // We checked the maximum-range position without finding a hit
                if (t >= max_range) {
                    return {max_range, false};
                }

                // Advance without stepping past max_range
                t = std::min(t + step, max_range);
            }
        }

        void integrate_beam(const BeamInput& beam) {
            /*
                1. Calculate the beam direction using robot.heading + beam_angle.
                2. Calculate its endpoint using reading.range.
                3. Walk from the robot toward that endpoint.
                4. Mark cells before the endpoint cell as FREE.
                5. If reading.hit is true, mark the endpoint cell OCCUPIED.
                6. Leave everything beyond the measurement unchanged.
            */
            double step = resolution_ * 0.1;
            double dx = beam.dx;
            double dy = beam.dy;

            double endpoint_x = beam.start.x + beam.range * dx;
            double endpoint_y = beam.start.y + beam.range * dy;

            uint32_t end_gx = 0, end_gy = 0;
            const bool endpoint_inside = worldToGrid(endpoint_x, endpoint_y, end_gx, end_gy);

            double t = 0.0;

            // Valid indices are smaller than data_.size().
            std::size_t previous_index = data_.size();

            while (true) {
                const double x = beam.start.x + t * dx;
                const double y = beam.start.y + t * dy;

                uint32_t gx, gy;
                if (!worldToGrid(x, y, gx, gy)) {
                    return;
                }

                const std::size_t index = getIndex(gx, gy);

                // A hit endpoint gets occupied evidence only
                if (beam.hit && endpoint_inside && gx == end_gx && gy == end_gy) {
                    log_odds_[index] += HIT_UPDATE;
                    return;
                }

                // Apply free evidence once per cell beam
                if (index != previous_index) {
                    log_odds_[index] += FREE_UPDATE;
                    previous_index = index;
                }

                // No hit: finish after processing the range endpoint
                if (t >= beam.range) {
                    return;
                }

                t = std::min(t + step, beam.range);
            }
        }

        // Grid dimensions must fit in int. The grid resolution must be positive.
        // Beam direction is precomputed; its length is approximately one, so t is meters.
        //
        // Boundary convention:
        // - Cells own their lower boundaries, matching worldToGrid().
        // - Free evidence requires a nonzero-length interval inside a cell.
        // - An exact corner crossing advances both axes, skipping point-only side cells.
        // - A hit endpoint's cell gets occupied evidence once, even for a boundary hit.
        // - A no-hit endpoint that only touches a new cell does not mark that cell free.

        void integrate_beam_dda(const BeamInput& beam) {
            if (!std::isfinite(beam.start.x) || !std::isfinite(beam.start.y) ||
                !std::isfinite(beam.dx) || !std::isfinite(beam.dy) ||
                !std::isfinite(beam.range) || beam.range < 0.0 ||
                (beam.dx == 0.0 && beam.dy == 0.0)) {
                return;
            }

            std::uint32_t start_gx, start_gy;
            if (!worldToGrid(beam.start.x, beam.start.y, start_gx, start_gy)) {
                return;  // The current project's robot always starts inside the grid.
            }

            // Signed coordinates allow stepping left/down and exiting at -1.
            int gx = static_cast<int>(start_gx);
            int gy = static_cast<int>(start_gy);
            const int step_x = (beam.dx > 0.0) - (beam.dx < 0.0);
            const int step_y = (beam.dy > 0.0) - (beam.dy < 0.0);

            const double endpoint_x = beam.start.x + beam.range * beam.dx;
            const double endpoint_y = beam.start.y + beam.range * beam.dy;
            std::uint32_t end_gx = 0, end_gy = 0;
            const bool endpoint_inside =
                worldToGrid(endpoint_x, endpoint_y, end_gx, end_gy);

            // t_max: distance to the next boundary on an axis.
            // t_delta: distance between successive boundaries on that axis.
            const double infinity = std::numeric_limits<double>::infinity();
            double t_max_x = infinity, t_max_y = infinity;
            double t_delta_x = infinity, t_delta_y = infinity;

            if (step_x != 0) {
                const double boundary_x =
                    origin_.x + (gx + (step_x > 0 ? 1 : 0)) * resolution_;
                t_max_x = (boundary_x - beam.start.x) / beam.dx;
                t_delta_x = resolution_ / std::abs(beam.dx);
                if (t_max_x < 0.0) t_max_x = 0.0;
            }
            if (step_y != 0) {
                const double boundary_y =
                    origin_.y + (gy + (step_y > 0 ? 1 : 0)) * resolution_;
                t_max_y = (boundary_y - beam.start.y) / beam.dy;
                t_delta_y = resolution_ / std::abs(beam.dy);
                if (t_max_y < 0.0) t_max_y = 0.0;
            }

            double t_enter = 0.0;

            while (gx >= 0 && gy >= 0 &&
                gx < static_cast<int>(width_) && gy < static_cast<int>(height_)) {
                const std::size_t index = getIndex(
                    static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(gy));

                // Never apply free evidence to this beam's occupied endpoint cell.
                if (beam.hit && endpoint_inside &&
                    gx == static_cast<int>(end_gx) && gy == static_cast<int>(end_gy)) {
                    break;
                }

                const double t_next = std::min(t_max_x, t_max_y);
                const double t_exit = std::min(t_next, beam.range);
                if (t_exit > t_enter) {
                    log_odds_[index] += FREE_UPDATE;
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

            // Explicit endpoint handling also covers a hit exactly on a cell corner.
            if (beam.hit && endpoint_inside) {
                log_odds_[getIndex(end_gx, end_gy)] += HIT_UPDATE;
            }
        }

        // Convert evidence into displayed states
        void refresh_states() {
            constexpr float threshold = 0.20f;

            for (std::size_t i = 0; i < log_odds_.size(); ++i) {
                if (log_odds_[i] > threshold) {
                    data_[i] = CellState::OCCUPIED;
                } else if (log_odds_[i] < -threshold) {
                    data_[i] = CellState::FREE;
                } else {
                    data_[i] = CellState::UNKNOWN;
                }
            }
        }

        // For inspecting raw evidence
        const std::vector<float>& log_odds() const {
            return log_odds_;
        }
};

// beam_count must be positive
// Beam angles are relative to the robot's heading
std::vector<LidarReading> simulate_scan(OccupancyGrid2D &world, Pose2D &robot, int beam_count, double max_range)
{
    const double pi = std::acos(-1.0);
    const double angle_increment = 2.0 * pi / beam_count;

    std::vector<LidarReading> readings;
    readings.reserve(beam_count);

    for (int i = 0; i < beam_count; ++i) {
        const double beam_angle = i * angle_increment;

        readings.push_back(
            world.trace_beam(robot, beam_angle, max_range)
        );
    }

    return readings;
}

// Convert each reading back into a world position and export to CSV
bool export_data(const std::vector<RecordedScan> &dataset, const std::string &filename)
{
    std::ofstream csvFile(filename);
    if (!csvFile.is_open()) {
        std::cerr << "Error opening CSV file\n";
        return false;
    }

    csvFile << "Scan ID,Robot X,Robot Y,Robot Heading,Beam Angle,Range,Hit,X endpoint,Y endpoint\n";
    csvFile << std::setprecision(std::numeric_limits<double>::max_digits10);

    // Iterate over RecordedScans
    for (std::size_t scan_id = 0; scan_id < dataset.size(); ++scan_id) {
        const RecordedScan &recorded = dataset[scan_id];
        const Pose2D &robot = recorded.pose;
        const auto &readings = recorded.readings;

        if (readings.empty()) {
            continue;
        }

        const double angle_increment = 2.0 * std::acos(-1.0) / readings.size();

        for (std::size_t i = 0; i < readings.size(); ++i) {
            double beam_angle = i * angle_increment;
            double world_angle = robot.heading + beam_angle;

            double endpoint_x = robot.position.x + readings[i].range * std::cos(world_angle);
            double endpoint_y = robot.position.y +readings[i].range * std::sin(world_angle);

            csvFile << scan_id << ","
                    << robot.position.x << ","
                    << robot.position.y << ","
                    << robot.heading << ","
                    << beam_angle << ","
                    << readings[i].range << ","
                    << readings[i].hit << ","
                    << endpoint_x << ","
                    << endpoint_y << "\n";
        }
    }

    csvFile.close();
    return static_cast<bool>(csvFile);
}

// Expects a nonempty vector
double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());

    const std::size_t middle = values.size() / 2;

    if (values.size() % 2 == 0) {
        return (values[middle - 1] + values[middle]) / 2.0;
    }

    return values[middle];
}

bool export_occupancy_grid(
    const GridSpec& grid,
    const std::vector<float>& scores,
    const OccupancyGrid2D& ground_truth,
    const std::string& filename
) {
    const std::size_t cell_count =
        static_cast<std::size_t>(grid.width) * grid.height;
    if (scores.size() != cell_count) {
        return false;
    }

    std::ofstream file(filename);
    if (!file) return false;

    file << "Grid X,Grid Y,Width,Height,Resolution,Origin X,Origin Y,"
            "Log Odds,State,Ground Truth\n";
    file << std::setprecision(std::numeric_limits<double>::max_digits10);

    // Keep this threshold consistent with refresh_states().
    constexpr float threshold = 0.20f;
    for (std::uint32_t gy = 0; gy < grid.height; ++gy) {
        for (std::uint32_t gx = 0; gx < grid.width; ++gx) {
            const std::size_t index =
                static_cast<std::size_t>(gy) * grid.width + gx;
            const float evidence = scores[index];
            const int state = evidence > threshold ? CellState::OCCUPIED
                            : evidence < -threshold ? CellState::FREE
                            : CellState::UNKNOWN;

            const double x = grid.origin.x + (gx + 0.5) * grid.resolution;
            const double y = grid.origin.y + (gy + 0.5) * grid.resolution;
            // Cast int8_t states to int so they are written as numbers, not chars.
            const int truth = static_cast<int>(ground_truth.getCellStateByWorld(x, y));

            file << gx << ',' << gy << ','
                 << grid.width << ',' << grid.height << ',' << grid.resolution << ','
                 << grid.origin.x << ',' << grid.origin.y << ','
                 << evidence << ',' << state << ',' << truth << '\n';
        }
    }

    file.close();
    return static_cast<bool>(file);
}

int main()
{
    // Define a 10x10 map, 1.0 meter resolution, origin at (0.0, 0.0)
    uint32_t h = 200;
    uint32_t w = 200;
    double res = 0.05;
    OccupancyGrid2D map(h, w, res, {0.0, 0.0});

    // Robot setup
    Pose2D robot{{2.5, 2.5}, 0.0};      // Places the robot at the center of cell (2, 2)

    const double world_width = w * res;
    const double world_height = h * res;
    constexpr double wall_thickness = 1.0;  // meters
    constexpr bool cluttered_scene = true;

    for (std::uint32_t gy = 0; gy < h; ++gy) {
        for (std::uint32_t gx = 0; gx < w; ++gx) {
            // Cell center in meters, assuming map origin is (0,0)
            const double x = (gx + 0.5) * res;
            const double y = (gy + 0.5) * res;

            const bool wall = x < wall_thickness || x >=world_width - wall_thickness ||
                              y < wall_thickness || y >= world_height - wall_thickness;

            const bool original_obstacle = x >= 5.0 && x < 6.0 && 
                                           y >= 5.0 && y < 6.0;
            
            const bool extra_obstacles = 
                (x >=3.5 && x < 4.0 && y >= 3.5 && y < 6.5) ||
                (x >= 6.5 && x < 7.0 && y >= 3.5 && y < 4.5) ||
                (x >= 4.5 && x < 6.5 && y >= 6.5 && y < 7.0);
            
            const bool obstacle = original_obstacle || (cluttered_scene && extra_obstacles);

            map.setCellState(gx, gy, (wall || obstacle) ? CellState::OCCUPIED : CellState::FREE);
        }
    }

    // Scan
    const int beam_count = 360;
    const double max_range = 10.0;

    const double pi = std::acos(-1.0);
    const Point2D corners[] = {
        {2.5, 2.5},
        {7.5, 2.5},
        {7.5, 7.5},
        {2.5, 7.5}
    };

    constexpr int poses_per_side = 100;
    std::vector<Pose2D> poses;
    poses.reserve(4 * poses_per_side);

    for (int side = 0; side < 4; ++side) {
        const Point2D &start = corners[side];
        const Point2D &end = corners[(side + 1) % 4];

        const double heading = std::atan2(end.y - start.y, end.x - start.x);

        for (int i = 0; i < poses_per_side; ++i) {
            const double fraction = static_cast<double>(i) / poses_per_side;

            poses.push_back({
                {
                    start.x + fraction * (end.x - start.x),
                    start.y + fraction * (end.y - start.y)
                },
                heading
            });
        }
    }

    std::vector<RecordedScan> dataset;

    for (auto &pose : poses) {
        dataset.push_back({
            pose,
            simulate_scan(map, pose, beam_count, max_range)
        });
    }

    constexpr std::size_t replay_count = 1;    // Try 1, 10, 100, 1000

    std::vector<RecordedScan> replayed_dataset;
    replayed_dataset.reserve(dataset.size() * replay_count);

    for (std::size_t replay = 0; replay < replay_count; ++replay) {
        replayed_dataset.insert(
            replayed_dataset.end(),
            dataset.begin(),
            dataset.end()
        );
    }

    // GPU wrapper -----------------------------------------
    const auto& scan = dataset.front();
    const auto& reading = scan.readings.front();

    const GridSpec grid{w, h, res, {0.0, 0.0}};

    std::vector<BeamInput> beams;

    for (const RecordedScan& recorded : replayed_dataset) {
        const auto &readings = recorded.readings;

        if (readings.empty()) {
            continue;
        }

        const double angle_increment = 2.0 * std::acos(-1.0) / readings.size();
        
        for (std::size_t i = 0; i < readings.size(); ++i) {
            const double angle = recorded.pose.heading + i * angle_increment;

            beams.push_back({
                recorded.pose.position,
                //recorded.pose.heading + i * angle_increment,
                std::cos(angle),
                std::sin(angle),
                readings[i].range,
                readings[i].hit
            });
        }
    }

    // end GPU wrapper -------------------------------------

    if (!export_data(dataset, "scan_data.csv")) {
        std::cerr << "Failed to export scan dataset\n";
    }

    // CPU occupancy mapper --------------------------------
    
    constexpr int warmup_runs = 3;
    constexpr int measured_runs = 20;

    std::vector<double> cpu_times;
    std::vector<double> gpu_times;
    std::vector<double> kernel_times;
    
    std::cout << "Scans per batch: " << replayed_dataset.size()
              << ", beams per batch: " << beams.size() << "\n";

    auto* workspace = create_gpu_workspace(grid, beams.size());

    for (int run = 0; run < warmup_runs + measured_runs; ++run) {
        // CPU: fresh map for every repetition
        const auto cpu_start = std::chrono::steady_clock().now();

        OccupancyGrid2D estimated_map(w, h, res, {0.0, 0.0});

        for (const BeamInput& beam : beams) {
            estimated_map.integrate_beam_dda(beam);
        }

        const auto cpu_stop = std::chrono::steady_clock().now();

        // GPU: the wrapper creates a fresh map
        float kernel_ms = 0.0f;
        const auto gpu_start = std::chrono::steady_clock().now();

        const auto gpu_scores = integrate_beams_gpu(*workspace, beams, kernel_ms);

        const auto gpu_stop = std::chrono::steady_clock().now();

        const double cpu_ms = std::chrono::duration<double, std::milli>(cpu_stop - cpu_start).count();
        const double gpu_ms = std::chrono::duration<double, std::milli>(gpu_stop - gpu_start).count();

        // CPU/GPU Correctness comparison
        // Both timers have stopped, so validation isn't timed
        const auto& cpu_scores = estimated_map.log_odds();

        if (cpu_scores.size() != gpu_scores.size()) {
            std::cerr << "CPU and GPU grid sizes differ\n";
        }

        constexpr float tolerance = 1e-3f;
        float max_error = 0.0f;
        std::size_t mismatches = 0;

        for (std::size_t i = 0; i < cpu_scores.size(); ++i) {
            const float error = std::abs(cpu_scores[i] - gpu_scores[i]);
            max_error = std::max(max_error, error);

            if (error > tolerance) {
                ++mismatches;
                std::cout << "Cell (" << i % w << ", " << i / w << ")"
                        << ": CPU=" << cpu_scores[i]
                        << ": GPU=" << gpu_scores[i] << "\n";
            }
        }

        std::cout << "Maximum evidence difference: " << max_error << '\n';
        std::cout << "Cells outside tolerance: " << mismatches << '\n';

        if (run >= warmup_runs) {
            cpu_times.push_back(cpu_ms);
            gpu_times.push_back(gpu_ms);
            kernel_times.push_back(kernel_ms);
        }

        // Export once, after the final measured run
        if (run == warmup_runs + measured_runs - 1) {
            if (!export_occupancy_grid(
                    grid,
                    gpu_scores,
                    map,  // Ground-truth world
                    "occupancy_gpu.csv")) {
                std::cerr << "Failed to export occupancy grid\n";
                return 1;
            }
        }
    }

    destroy_gpu_workspace(workspace);

    const double cpu_median = median(cpu_times);
    const double gpu_median = median(gpu_times);
    const double kernel_median = median(kernel_times);

    std::cout << "Median CPU total: " << cpu_median << " ms\n";
    std::cout << "Median GPU total: " << gpu_median << " ms\n";
    std::cout << "Median kernel: " << kernel_median << " ms\n";

    std::cout << "Total speedup: "
            << cpu_median / gpu_median << "x\n";

    std::cout << "Compute speedup: "
            << cpu_median / kernel_median << "x\n";

    // estimated_map.refresh_states();
    // std::cout << "Estimated map after scans:\n";
    // estimated_map.visualize();

    // To run: nvcc -O2 -std=c++17 gpu_world.cpp kernel.cu -o occupancy_gpu
    // nvcc -O2 -std=c++17 --fmad=false -Xcompiler=-ffp-contract=off gpu_world.cpp kernel.cu -o occupancy_gpu_check

    return 0;
}


