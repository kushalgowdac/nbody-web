# N-body Parallel Lab

A local web app that runs the C++ simulation (serial / OpenMP / MPI / hybrid) on your computer,
plays the particles in 3D, compares force laws, and draws speedup graphs. It is not hosted on
GitHub Pages: the Python server and C++ programs run locally on the computer using the app.

## Get started

    git clone https://github.com/kushalgowdac/nbody-web.git
    cd nbody-web
    python3 server.py

Open the URL printed in the terminal (normally http://localhost:8000). The first time, click
**Build programs**. Press Ctrl+C in the terminal to stop the server.

## Requirements

- Python 3
- A C++17 compiler with OpenMP support (for example, `g++`)
- MPI compiler/runtime (`openmpi`), optional for MPI and hybrid modes
- NumPy, Matplotlib, and Pillow, optional for the **Create GIF + figures** button

On Fedora, install the compiler and MPI packages with:

    sudo dnf install gcc-c++ openmpi openmpi-devel python3
    # Optional plotting dependencies, only for "Create GIF + figures":
    python3 -m venv .venv
    source .venv/bin/activate
    pip install numpy matplotlib pillow

## Tabs
- **Run & watch**: one force law. Drag to rotate, scroll to zoom, hover a particle for its position/speed, and double-click or use **Reset camera** to reset. Colour = speed. Graphs show how the cloud spreads or collapses.
- **Compare all forces**: the 4 force laws from the same initial positions, velocities, and masses, side by side, with one shared timeline. Charge assignment follows each force law.
  "Create GIF + figures" makes report-ready images.
- **Benchmark**: compares OpenMP, MPI, and Hybrid at matched total worker counts; a serial baseline is added automatically. Use the same workload and 3+ repeats. Filter the graph to one particle count, switch between speedup and efficiency, and hover a point for timing details. The ideal-scaling reference is optional. Trajectory writing is disabled during timing; download the raw CSV.
- **Help**: the run data-flow, differences between force comparison and CPU benchmarking, models, forces and units.

**These are separate experiments:** “Compare all forces” changes the interaction law while holding the execution settings fixed; “Benchmark” changes the CPU execution model while holding the workload fixed. Hybrid uses 2 MPI processes × W/2 OpenMP threads for an even total worker count W. MPI and Hybrid require working MPI compiler/runtime tools.

The Benchmark page reports speedup as mean serial time divided by mean parallel time. Its `calc_s` includes per-step MPI gathers while `comm_s` also reports gather time, so those two columns overlap and must not be summed.

## Optional Google Colab GPU experiment

[`nbody_gpu_colab.ipynb`](./nbody_gpu_colab.ipynb) is a separate PyTorch CPU-vs-CUDA experiment using the same force equations and a seeded state shared by both backends. Run it in a Colab runtime with a GPU accelerator. It validates short CPU/GPU results before timing and reports host-to-device transfer separately. Its PyTorch timings and NumPy-generated initial state are not directly comparable to this dashboard's C++ benchmark or `std::mt19937_64` runs.

## Good first settings
300 particles, 1000 steps, OpenMP with 4 threads. Time grows with N squared x steps, so go slowly up.
For benchmarks use the charger, close other apps, and 3-5 repeats.

## Troubleshooting
- "MPI x" badge: `sudo dnf install openmpi openmpi-devel` (the page also looks in /usr/lib64/openmpi/bin).
- "C++ x": `sudo dnf install gcc-c++`.
- Port busy: `python3 server.py --port 8001`.
- A model says "build first": press **Build programs** and read the red message in the log box.
- Units: all quantities are dimensionless simulation units (box side L = 1, time = step x 0.001).
