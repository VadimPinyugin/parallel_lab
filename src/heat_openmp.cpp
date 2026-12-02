#include "heat_common.hpp"

#include <chrono>
#include <omp.h>

int main(int argc, char** argv) {
    try {
        const heat::Config cfg = heat::parse_args(argc, argv);
        if (cfg.threads > 0) omp_set_num_threads(cfg.threads);
        const int n = cfg.n;
        const int width = n + 1;
        const int steps = heat::stable_steps(cfg);
        const double h = 1.0 / n;
        const double dt = cfg.final_time / steps;
        const double r = dt / (h * h);
        const int workers = omp_get_max_threads();

        std::vector<double> current(static_cast<std::size_t>(width) * width, 0.0);
        std::vector<double> next(current.size(), 0.0);
        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 1; i < n; ++i)
            for (int j = 1; j < n; ++j)
                current[heat::index(i, j, width)] = heat::exact(i * h, j * h, 0.0);

        const auto started = std::chrono::steady_clock::now();
        for (int step = 0; step < steps; ++step) {
            #pragma omp parallel for schedule(static)
            for (int i = 1; i < n; ++i) {
                for (int j = 1; j < n; ++j) {
                    const auto c = heat::index(i, j, width);
                    next[c] = current[c] + r * (current[c - width] + current[c + width]
                               + current[c - 1] + current[c + 1] - 4.0 * current[c]);
                }
            }
            std::swap(current, next);
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

        double max_error = 0.0;
        #pragma omp parallel for collapse(2) reduction(max:max_error) schedule(static)
        for (int i = 0; i <= n; ++i)
            for (int j = 0; j <= n; ++j)
                max_error = std::max(max_error, std::abs(current[heat::index(i, j, width)]
                                               - heat::exact(i * h, j * h, cfg.final_time)));
        heat::print_result("openmp", cfg, workers, steps, seconds, max_error);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
