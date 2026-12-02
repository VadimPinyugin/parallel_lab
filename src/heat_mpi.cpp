#include "heat_common.hpp"

#include <mpi.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        const heat::Config cfg = heat::parse_args(argc, argv);
        const int n = cfg.n;
        const int global_rows = n - 1; // only interior rows are distributed
        if (ranks > global_rows) {
            if (rank == 0) std::cerr << "Error: number of MPI processes must not exceed N - 1\n";
            MPI_Finalize();
            return EXIT_FAILURE;
        }

        const int base = global_rows / ranks;
        const int extra = global_rows % ranks;
        const int local_rows = base + (rank < extra ? 1 : 0);
        const int first_global_row = 1 + rank * base + std::min(rank, extra);
        const int width = n + 1;
        const int steps = heat::stable_steps(cfg);
        const double h = 1.0 / n;
        const double dt = cfg.final_time / steps;
        const double r = dt / (h * h);

        std::vector<double> current(static_cast<std::size_t>(local_rows + 2) * width, 0.0);
        std::vector<double> next(current.size(), 0.0);
        for (int i = 1; i <= local_rows; ++i) {
            const int gi = first_global_row + i - 1;
            for (int j = 1; j < n; ++j)
                current[heat::index(i, j, width)] = heat::exact(gi * h, j * h, 0.0);
        }

        MPI_Barrier(MPI_COMM_WORLD);
        const double started = MPI_Wtime();
        for (int step = 0; step < steps; ++step) {
            MPI_Status status;
            if (rank > 0) {
                MPI_Sendrecv(&current[heat::index(1, 0, width)], width, MPI_DOUBLE, rank - 1, 0,
                             &current[heat::index(0, 0, width)], width, MPI_DOUBLE, rank - 1, 1,
                             MPI_COMM_WORLD, &status);
            }
            if (rank + 1 < ranks) {
                MPI_Sendrecv(&current[heat::index(local_rows, 0, width)], width, MPI_DOUBLE, rank + 1, 1,
                             &current[heat::index(local_rows + 1, 0, width)], width, MPI_DOUBLE, rank + 1, 0,
                             MPI_COMM_WORLD, &status);
            }
            for (int i = 1; i <= local_rows; ++i) {
                for (int j = 1; j < n; ++j) {
                    const auto c = heat::index(i, j, width);
                    next[c] = current[c] + r * (current[c - width] + current[c + width]
                               + current[c - 1] + current[c + 1] - 4.0 * current[c]);
                }
            }
            std::swap(current, next);
        }
        const double local_seconds = MPI_Wtime() - started;

        double local_error = 0.0;
        for (int i = 1; i <= local_rows; ++i) {
            const int gi = first_global_row + i - 1;
            for (int j = 1; j < n; ++j)
                local_error = std::max(local_error, std::abs(current[heat::index(i, j, width)]
                                             - heat::exact(gi * h, j * h, cfg.final_time)));
        }
        double max_error = 0.0, elapsed = 0.0;
        MPI_Reduce(&local_error, &max_error, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_seconds, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0) heat::print_result("mpi", cfg, ranks, steps, elapsed, max_error);
    } catch (const std::exception& error) {
        if (rank == 0) std::cerr << "Error: " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
    }
    MPI_Finalize();
    return EXIT_SUCCESS;
}
