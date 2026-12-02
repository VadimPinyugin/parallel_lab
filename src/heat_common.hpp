#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace heat {

struct Config {
    int n = 128;              // Number of equal intervals along each side.
    double final_time = 0.01;
    int threads = 0;          // 0 means runtime default for OpenMP.
};

inline Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int k = 1; k < argc; ++k) {
        const std::string arg = argv[k];
        auto value = [&](const char* name) -> const char* {
            if (k + 1 >= argc) throw std::invalid_argument(std::string("Missing value after ") + name);
            return argv[++k];
        };
        if (arg == "--n") cfg.n = std::stoi(value("--n"));
        else if (arg == "--time") cfg.final_time = std::stod(value("--time"));
        else if (arg == "--threads") cfg.threads = std::stoi(value("--threads"));
        else if (arg == "--help") {
            std::cout << "Usage: --n N --time T [--threads P]\n";
            std::exit(EXIT_SUCCESS);
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }
    if (cfg.n < 2) throw std::invalid_argument("N must be at least 2");
    if (cfg.final_time <= 0.0) throw std::invalid_argument("Final time must be positive");
    if (cfg.threads < 0) throw std::invalid_argument("Thread count cannot be negative");
    return cfg;
}

inline double exact(double x, double y, double t) {
    constexpr double pi = 3.141592653589793238462643383279502884;
    return std::sin(pi * x) * std::sin(pi * y) * std::exp(-2.0 * pi * pi * t);
}

inline int stable_steps(const Config& cfg) {
    constexpr double safety = 0.24; // dt / h^2 < 1/4, explicit 2D stability condition.
    const double h = 1.0 / cfg.n;
    return static_cast<int>(std::ceil(cfg.final_time / (safety * h * h)));
}

inline void print_result(const char* mode, const Config& cfg, int workers, int steps,
                         double elapsed_seconds, double max_error) {
    const double dt = cfg.final_time / steps;
    std::cout << std::setprecision(12)
              << "mode=" << mode
              << ",n=" << cfg.n
              << ",workers=" << workers
              << ",steps=" << steps
              << ",dt=" << dt
              << ",seconds=" << elapsed_seconds
              << ",max_error=" << max_error << '\n';
}

inline std::size_t index(int i, int j, int width) {
    return static_cast<std::size_t>(i) * width + j;
}

} // namespace heat
