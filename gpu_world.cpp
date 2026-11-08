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

        void integrate_beam(const Pose2D &robot, double beam_angle, const LidarReading &reading) {
            /*
                1. Calculate the beam direction using robot.heading + beam_angle.
                2. Calculate its endpoint using reading.range.
                3. Walk from the robot toward that endpoint.
                4. Mark cells before the endpoint cell as FREE.
                5. If reading.hit is true, mark the endpoint cell OCCUPIED.
                6. Leave everything beyond the measurement unchanged.
            */
            double step = resolution_ * 0.1;
            double angle = robot.heading + beam_angle;
            double dx = std::cos(angle);
            double dy = std::sin(angle);

            double endpoint_x = robot.position.x + reading.range * dx;
            double endpoint_y = robot.position.y + reading.range * dy;

            uint32_t end_gx = 0, end_gy = 0;
            const bool endpoint_inside = worldToGrid(endpoint_x, endpoint_y, end_gx, end_gy);

            double t = 0.0;

            // Valid indices are smaller than data_.size().
            std::size_t previous_index = data_.size();

            while (true) {
                const double x = robot.position.x + t * dx;
                const double y = robot.position.y + t * dy;

                uint32_t gx, gy;
                if (!worldToGrid(x, y, gx, gy)) {
                    return;
                }

                // A hit makes only the endpoint cell occupied
                // Check this before applying any free-space update
                if (reading.hit && endpoint_inside && gx == end_gx && gy == end_gy) {
                    log_odds_[getIndex(gx, gy)] += HIT_UPDATE;
                    return;
                }

                // Update each distinct cell only once per beam
                // Counting every sample would make confidence depend on step size
                const size_t index = getIndex(gx, gy);

                if (index != previous_index) {
                    log_odds_[index] += FREE_UPDATE;
                    previous_index = index;
                }

                // No hit: finish after processing the range endpoint
                if (t >= reading.range) {
                    return;
                }

                t = std::min(t + step, reading.range);
            }
        }

        void integrate_scan(const RecordedScan &recorded) {
            const auto &readings = recorded.readings;

            if (readings.empty()) {
                return;
            }

            const double angle_increment = 2.0 * std::acos(-1.0) / readings.size();

            for (size_t i = 0; i < readings.size(); ++i) {
                const double beam_angle = i * angle_increment;

                integrate_beam(recorded.pose, beam_angle, readings[i]);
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

int main()
{
    // Define a 10x10 map, 1.0 meter resolution, origin at (0.0, 0.0)
    uint32_t h = 10;
    uint32_t w = 10;
    double res = 1.0;
    OccupancyGrid2D map(h, w, res, {0.0, 0.0});

    // Robot setup
    Pose2D robot{{2.5, 2.5}, 0.0};      // Places the robot at the center of cell (2, 2)

    // Ground-truth world. Start with free space
    for (uint32_t y = 0; y < w; ++y) {
        for (uint32_t x = 0; x < h; ++x) {
            map.setCellState(x, y, CellState::FREE);
        }
    }

    // Set boundary walls
    for (uint32_t i = 0; i < h; ++i) {
        map.setCellState(i, 0, CellState::OCCUPIED);
        map.setCellState(i, h - 1, CellState::OCCUPIED);
        map.setCellState(0, i, CellState::OCCUPIED);
        map.setCellState(h - 1, i, CellState::OCCUPIED);
    }

    // Set obstacles
    map.setCellState(5, 5, CellState::OCCUPIED);

    // Scan
    const int beam_count = 360;
    const double max_range = 10.0;

    const double pi = std::acos(-1.0);
    std::vector<Pose2D> poses = {
        {{2.5, 2.5}, 0.0},
        {{7.5, 2.5}, pi / 2.0},
        {{7.5, 7.5}, pi},
        {{2.5, 7.5}, -pi / 2.0}
    };

    std::vector<RecordedScan> dataset;

    for (auto &pose : poses) {
        dataset.push_back({
            pose,
            simulate_scan(map, pose, beam_count, max_range)
        });
    }

    // GPU wrapper -----------------------------------------
    const auto& scan = dataset.front();
    const auto& reading = scan.readings.front();

    const GridSpec grid{w, h, res, {0.0, 0.0}};
    const BeamInput beam{
        scan.pose.position,
        scan.pose.heading,  // Beam 0 has zero relative angle
        reading.range,
        reading.hit
    };

    std::vector<BeamInput> beams;

    for (const RecordedScan& recorded : dataset) {
        const auto &readings = recorded.readings;

        if (readings.empty()) {
            continue;
        }

        const double angle_increment = 2.0 * std::acos(-1.0) / readings.size();

        for (std::size_t i = 0; i < readings.size(); ++i) {
            beams.push_back({
                recorded.pose.position,
                recorded.pose.heading + i * angle_increment,
                readings[i].range,
                readings[i].hit
            });
        }
    }

    float kernel_ms = 0.0f;

    (void)integrate_beams_gpu(grid, beams, kernel_ms);     // Warm-up call

    const auto gpu_start = std::chrono::steady_clock().now();

    const auto gpu_scores = integrate_beams_gpu(grid, beams, kernel_ms);

    const auto gpu_stop = std::chrono::steady_clock().now();

    double gpu_total_ms = std::chrono::duration<double, std::milli>(gpu_stop - gpu_start).count();

    std::cout << "Integrated " << beams.size() << " beams\n";

    // end GPU wrapper -------------------------------------

    if (!export_data(dataset, "scan_data.csv")) {
        std::cerr << "Failed to export scan dataset\n";
    }

    // CPU occupancy mapper --------------------------------
    

    const auto cpu_start = std::chrono::steady_clock().now();

    OccupancyGrid2D estimated_map(h, w, res, {0.0, 0.0});
    
    for (const RecordedScan &recorded : dataset) {
        estimated_map.integrate_scan(recorded);
    }

    const auto cpu_stop = std::chrono::steady_clock().now();

    const double cpu_ms = std::chrono::duration<double, std::milli>(cpu_stop - cpu_start).count();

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

    std::cout << "CPU total time: " << cpu_ms << " ms\n";
    std::cout << "GPU total time: " << gpu_total_ms << " ms\n";
    std::cout << "Kernel time: " << kernel_ms << " ms\n";
    std::cout << "Total speedup = " << cpu_ms / gpu_total_ms << "x\n";
    std::cout << "Compute speedup = " << cpu_ms / kernel_ms << "x\n";

    estimated_map.refresh_states();
    std::cout << "Estimated map after scans:\n";
    estimated_map.visualize();

    // To run: nvcc -O2 -std=c++17 gpu_world.cpp kernel.cu -o occupancy_gpu

    return 0;
}


