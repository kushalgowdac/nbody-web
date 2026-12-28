// nbody_fixed.cpp -- corrected N-body simulation (OpenMP, optional MPI)
//
// BUILD
//   OpenMP : g++ -O3 -march=native -fopenmp -std=c++17 nbody_fixed.cpp -o nbody_omp
//   Serial : g++ -O3 -march=native -std=c++17 nbody_fixed.cpp -o nbody_serial
//   MPI    : mpicxx -O3 -march=native -std=c++17 -DUSE_MPI nbody_fixed.cpp -o nbody_mpi
//   Hybrid : mpicxx -O3 -march=native -fopenmp -std=c++17 -DUSE_MPI nbody_fixed.cpp -o nbody_hybrid
//
// WHAT IS FIXED (compared with the baseline repository)
//   1. Owner-computes: particle i only WRITES its own acceleration -> no data race,
//      no lost reaction forces, every particle feels ALL others (j != i, "continue").
//   2. Every particle does the same amount of work -> block distribution in MPI is balanced.
//   3. Correct distance law: a = k * d / (r^2 + eps^2)^(3/2)  (1/r^2 falloff, softened).
//   4. Correct Coulomb sign (like charges repel) and acceleration = force / mass.
//   5. Same random seed -> identical initial conditions for every force law.
//   6. Leapfrog (kick-drift-kick) integrator; energy / momentum diagnostics.
//   7. Calculation time and output-writing time are reported separately.
//
// UNITS: dimensionless "simulation units". Box side L = 1 (length unit), masses ~ 1 (mass unit),
//        time unit follows from the coupling g (mean-field acceleration ~ g). No SI units.
//
// OUTPUT FORMAT (compatible with the baseline renderer): first line "N L nframes-1",
//        then, for each saved frame, N lines "x y z".

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef USE_MPI
#include <mpi.h>
#endif

enum Force { GRAV = 0, ASSIST = 1, COULOMB = 2, REPULSIVE = 3 };

struct Params {
    int n = 300, steps = 1000, save_every = 1, diag_every = 10, threads = 0;
    unsigned seed = 42;
    double L = 1.0, dt = 0.001, g = 10.0, eps = 0.02, rc = 0.08, v0 = 0.3;
    Force force = GRAV;
    bool walls = true, write_out = true, test2 = false;
    std::string out = "out.txt", diag = "diag.csv";
};

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------- forces
// acceleration of particle i from all j != i (owner-computes, no writes to other particles)
template <int F>
static void accel_range(const double* x, const double* m, const double* q, int n, int s, int e,
                        double* a, double kappa, double eps2, double rc2) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = s; i < e; ++i) {
        double ax = 0, ay = 0, az = 0;
        const double xi = x[3 * i], yi = x[3 * i + 1], zi = x[3 * i + 2];
        const double inv_mi = 1.0 / m[i];
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;  // skip self ("continue", NOT loop termination)
            const double dx = x[3 * j] - xi, dy = x[3 * j + 1] - yi, dz = x[3 * j + 2] - zi;
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double s2 = r2 + eps2;
            const double inv3 = 1.0 / (s2 * std::sqrt(s2));
            double c;
            if (F == GRAV) {
                c = kappa * m[j] * inv3;                         // attraction
            } else if (F == ASSIST) {
                c = kappa * m[j] * inv3;                         // attraction far away ...
                if (r2 < rc2) c = -3.0 * c;                      // ... repulsive core up close
            } else if (F == COULOMB) {
                c = -kappa * q[i] * q[j] * inv3 * inv_mi;        // like charges repel
            } else {
                c = -kappa * inv3 * inv_mi;                      // all charges +1 -> pure repulsion
            }
            ax += c * dx; ay += c * dy; az += c * dz;
        }
        a[3 * i] = ax; a[3 * i + 1] = ay; a[3 * i + 2] = az;
    }
}

static void accel(Force f, const double* x, const double* m, const double* q, int n, int s, int e,
                  double* a, const Params& P) {
    const double kappa = P.g / P.n, eps2 = P.eps * P.eps, rc2 = P.rc * P.rc;
    switch (f) {
        case GRAV:      accel_range<GRAV>(x, m, q, n, s, e, a, kappa, eps2, rc2); break;
        case ASSIST:    accel_range<ASSIST>(x, m, q, n, s, e, a, kappa, eps2, rc2); break;
        case COULOMB:   accel_range<COULOMB>(x, m, q, n, s, e, a, kappa, eps2, rc2); break;
        case REPULSIVE: accel_range<REPULSIVE>(x, m, q, n, s, e, a, kappa, eps2, rc2); break;
    }
}

// pair potential consistent with the force above (so total energy can be checked)
static double pair_pe(Force f, double r2, double mi, double mj, double qi, double qj, const Params& P) {
    const double kappa = P.g / P.n, s = std::sqrt(r2 + P.eps * P.eps);
    switch (f) {
        case GRAV:   return -kappa * mi * mj / s;
        case ASSIST: {
            const double Ug = -kappa * mi * mj / s;
            if (r2 >= P.rc * P.rc) return Ug;
            const double Urc = -kappa * mi * mj / std::sqrt(P.rc * P.rc + P.eps * P.eps);
            return Urc - 3.0 * (Ug - Urc);
        }
        case COULOMB:   return kappa * qi * qj / s;
        case REPULSIVE: return kappa / s;
    }
    return 0;
}

// ---------------------------------------------------------------- diagnostics
struct Diag { double ke, pe, px, py, pz, mean_r, rg, vrms, nn; };

static Diag diagnostics(const double* x, const double* v, const double* m, const double* q,
                        int n, const Params& P) {
    double M = 0, cx = 0, cy = 0, cz = 0, ke = 0, px = 0, py = 0, pz = 0, v2 = 0;
    for (int i = 0; i < n; ++i) {
        M += m[i]; cx += m[i] * x[3 * i]; cy += m[i] * x[3 * i + 1]; cz += m[i] * x[3 * i + 2];
        const double vv = v[3 * i] * v[3 * i] + v[3 * i + 1] * v[3 * i + 1] + v[3 * i + 2] * v[3 * i + 2];
        ke += 0.5 * m[i] * vv; v2 += vv;
        px += m[i] * v[3 * i]; py += m[i] * v[3 * i + 1]; pz += m[i] * v[3 * i + 2];
    }
    cx /= M; cy /= M; cz /= M;
    double sr = 0, srg = 0;
    for (int i = 0; i < n; ++i) {
        const double dx = x[3 * i] - cx, dy = x[3 * i + 1] - cy, dz = x[3 * i + 2] - cz;
        const double d2 = dx * dx + dy * dy + dz * dz;
        sr += std::sqrt(d2); srg += m[i] * d2;
    }
    double pe = 0, nn = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : pe, nn)
#endif
    for (int i = 0; i < n; ++i) {
        double best = 1e300;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            const double dx = x[3 * j] - x[3 * i], dy = x[3 * j + 1] - x[3 * i + 1], dz = x[3 * j + 2] - x[3 * i + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < best) best = r2;
            if (j > i) pe += pair_pe(P.force, r2, m[i], m[j], q[i], q[j], P);
        }
        nn += std::sqrt(best);
    }
    return Diag{ke, pe, px, py, pz, sr / n, std::sqrt(srg / M), std::sqrt(v2 / n), nn / n};
}

static const char* fname(Force f) {
    static const char* n[] = {"gravitational", "assist", "coulomb", "repulsive"};
    return n[f];
}

static bool parse(int argc, char** argv, Params& P) {
    for (int k = 1; k < argc; ++k) {
        std::string a = argv[k];
        auto next = [&]() -> const char* { return (k + 1 < argc) ? argv[++k] : ""; };
        if (a == "-n") P.n = std::atoi(next());
        else if (a == "--steps") P.steps = std::atoi(next());
        else if (a == "--seed") P.seed = (unsigned)std::atoi(next());
        else if (a == "--dt") P.dt = std::atof(next());
        else if (a == "--g") P.g = std::atof(next());
        else if (a == "--eps") P.eps = std::atof(next());
        else if (a == "--rc") P.rc = std::atof(next());
        else if (a == "--v0") P.v0 = std::atof(next());
        else if (a == "--walls") P.walls = std::atoi(next()) != 0;
        else if (a == "--save-every") P.save_every = std::max(1, std::atoi(next()));
        else if (a == "--diag-every") P.diag_every = std::max(1, std::atoi(next()));
        else if (a == "--out") P.out = next();
        else if (a == "--diag") P.diag = next();
        else if (a == "--no-out") P.write_out = false;
        else if (a == "--threads") P.threads = std::atoi(next());
        else if (a == "--test2") P.test2 = true;
        else if (a == "--force" || a == "-f") {
            std::string f = next();
            if (f == "gravitational" || f == "grav") P.force = GRAV;
            else if (f == "assist") P.force = ASSIST;
            else if (f == "coulomb") P.force = COULOMB;
            else if (f == "repulsive" || f == "proton") P.force = REPULSIVE;
            else { std::fprintf(stderr, "unknown force %s\n", f.c_str()); return false; }
        } else {
            std::fprintf(stderr,
                "usage: %s -n N --steps S --force gravitational|assist|coulomb|repulsive\n"
                "  [--seed s --dt dt --g g --eps e --rc rc --v0 v --walls 0|1 --save-every k\n"
                "   --diag-every k --out file --diag file --no-out --threads t --test2]\n", argv[0]);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    int rank = 0, size = 1;
#ifdef USE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
    Params P;
    if (!parse(argc, argv, P)) {
#ifdef USE_MPI
        MPI_Finalize();
#endif
        return 1;
    }
#ifdef _OPENMP
    if (P.threads > 0) omp_set_num_threads(P.threads);
    const int nthreads = omp_get_max_threads();
#else
    const int nthreads = 1;
#endif
    if (P.test2) { P.n = 2; P.walls = false; }
    const int n = P.n;

    // ------------- identical initial conditions on every rank (same seed, same draw order)
    std::vector<double> x(3 * n), v(3 * n), a(3 * n, 0.0), m(n), q(n);
    std::mt19937_64 gen(P.seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    for (int i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d) x[3 * i + d] = P.L * (0.1 + 0.8 * U(gen));
        for (int d = 0; d < 3; ++d) v[3 * i + d] = (2.0 * U(gen) - 1.0) * P.v0;
        m[i] = 0.5 + U(gen);
        q[i] = (U(gen) < 0.5) ? 1.0 : -1.0;
    }
    if (P.test2) {  // two particles at rest, 0.2 apart
        const double c[2][3] = {{0.4, 0.5, 0.5}, {0.6, 0.5, 0.5}};
        for (int i = 0; i < 2; ++i) { m[i] = 1.0; for (int d = 0; d < 3; ++d) { x[3 * i + d] = c[i][d]; v[3 * i + d] = 0; } }
        q[0] = 1.0; q[1] = (P.force == COULOMB) ? -1.0 : 1.0;
    }
    if (P.force == REPULSIVE) std::fill(q.begin(), q.end(), 1.0);
    {   // remove net momentum so centre of mass does not drift
        double M = 0, p[3] = {0, 0, 0};
        for (int i = 0; i < n; ++i) { M += m[i]; for (int d = 0; d < 3; ++d) p[d] += m[i] * v[3 * i + d]; }
        for (int i = 0; i < n; ++i) for (int d = 0; d < 3; ++d) v[3 * i + d] -= p[d] / M;
    }

    // block distribution (balanced, because every particle does the same work)
    std::vector<int> cnt(size), disp(size), cnt3(size), disp3(size);
    for (int r = 0, o = 0; r < size; ++r) {
        cnt[r] = n / size + (r < n % size ? 1 : 0); disp[r] = o; o += cnt[r];
        cnt3[r] = 3 * cnt[r]; disp3[r] = 3 * disp[r];
    }
    const int s = disp[rank], e = s + cnt[rank];
    double t_comm = 0;
    auto gather = [&](std::vector<double>& arr) {
#ifdef USE_MPI
        const double t0 = now();
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, arr.data(), cnt3.data(), disp3.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        t_comm += now() - t0;
#else
        (void)arr;
#endif
    };

    FILE* fo = nullptr; FILE* fd = nullptr;
    double t_write = 0, t_diag = 0, t_calc = 0;
    const int nframes = P.steps / P.save_every;
    if (rank == 0) {
        if (P.write_out) { fo = std::fopen(P.out.c_str(), "w"); std::fprintf(fo, "%d %g %d\n", n, P.L, nframes); }
        fd = std::fopen(P.diag.c_str(), "w");
        std::fprintf(fd, "step,time,ke,pe,etot,px,py,pz,pnorm,mean_r,rg,vrms,mean_nn\n");
    }
    auto write_frame = [&]() {
        if (rank != 0 || !fo) return;
        const double t0 = now();
        for (int i = 0; i < n; ++i) std::fprintf(fo, "%.6g %.6g %.6g\n", x[3 * i], x[3 * i + 1], x[3 * i + 2]);
        t_write += now() - t0;
    };
    auto do_diag = [&](int step) {
        std::vector<double> vg = v;  // velocities of other ranks are needed on rank 0
        gather(vg);
        if (rank != 0) return;
        const double t0 = now();
        const Diag d = diagnostics(x.data(), vg.data(), m.data(), q.data(), n, P);
        std::fprintf(fd, "%d,%.6f,%.9g,%.9g,%.9g,%.3e,%.3e,%.3e,%.3e,%.6g,%.6g,%.6g,%.6g\n", step, step * P.dt,
                     d.ke, d.pe, d.ke + d.pe, d.px, d.py, d.pz, std::sqrt(d.px * d.px + d.py * d.py + d.pz * d.pz),
                     d.mean_r, d.rg, d.vrms, d.nn);
        t_diag += now() - t0;
    };

    double t_start = now();
    accel(P.force, x.data(), m.data(), q.data(), n, s, e, a.data(), P);

    if (P.test2) {
        std::printf("TWO-PARTICLE TEST (force=%s, equal masses, at rest, 0.2 apart on the x axis)\n", fname(P.force));
        std::printf("a0 = (%.6f, %.6f, %.6f)\na1 = (%.6f, %.6f, %.6f)\n", a[0], a[1], a[2], a[3], a[4], a[5]);
        const bool opp = std::fabs(a[0] + a[3]) < 1e-12 && std::fabs(a[1] + a[4]) < 1e-12 && std::fabs(a[2] + a[5]) < 1e-12;
        const bool both = std::fabs(a[0]) > 1e-9 && std::fabs(a[3]) > 1e-9;
        std::printf("equal and opposite (Newton's 3rd law): %s ; both particles accelerate: %s\n",
                    opp ? "PASS" : "FAIL", both ? "PASS" : "FAIL");
        const char* dir = (a[0] > 0) ? "particle 0 accelerates toward +x (toward particle 1): ATTRACTION"
                                     : "particle 0 accelerates toward -x (away from particle 1): REPULSION";
        std::printf("%s\n", dir);
    }

    if (!P.test2) do_diag(0);
    write_frame();

    for (int step = 1; step <= P.steps; ++step) {
        const double t0 = now();
        for (int i = s; i < e; ++i)   // kick (half) + drift
            for (int d = 0; d < 3; ++d) {
                double& vi = v[3 * i + d]; double& xi = x[3 * i + d];
                vi += 0.5 * P.dt * a[3 * i + d];
                xi += P.dt * vi;
                if (P.walls) while (xi < 0 || xi > P.L) { xi = (xi < 0) ? -xi : 2 * P.L - xi; vi = -vi; }
            }
        gather(x);
        accel(P.force, x.data(), m.data(), q.data(), n, s, e, a.data(), P);
        for (int i = s; i < e; ++i)   // kick (half)
            for (int d = 0; d < 3; ++d) v[3 * i + d] += 0.5 * P.dt * a[3 * i + d];
        t_calc += now() - t0;
        if (step % P.diag_every == 0 || step == P.steps) do_diag(step);
        if (step % P.save_every == 0) write_frame();
    }
    const double total = now() - t_start;
    if (rank == 0) {
        if (fo) std::fclose(fo);
        std::fclose(fd);
        if (!P.test2)
            std::printf("RESULT,force=%s,n=%d,steps=%d,ranks=%d,threads=%d,calc_s=%.4f,comm_s=%.4f,write_s=%.4f,diag_s=%.4f,total_s=%.4f\n",
                        fname(P.force), n, P.steps, size, nthreads, t_calc, t_comm, t_write, t_diag, total);
    }
#ifdef USE_MPI
    MPI_Finalize();
#endif
    return 0;
}
