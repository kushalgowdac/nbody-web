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
- **Run & watch**: one force law. Drag the box to rotate. Colour = speed. Graphs show how the cloud spreads or collapses.
- **Compare all forces**: the 4 force laws from the SAME starting particles, side by side, with one shared timeline.
  "Create GIF + figures" makes report-ready images.
- **Benchmark**: repeats runs for different thread/process counts and draws speedup, efficiency and a table; download CSV.
- **Help**: explanations of models, forces and units.

## Good first settings
300 particles, 1000 steps, OpenMP with 4 threads. Time grows with N squared x steps, so go slowly up.
For benchmarks use the charger, close other apps, and 3-5 repeats.

## Troubleshooting
- "MPI x" badge: `sudo dnf install openmpi openmpi-devel` (the page also looks in /usr/lib64/openmpi/bin).
- "C++ x": `sudo dnf install gcc-c++`.
- Port busy: `python3 server.py --port 8001`.
- A model says "build first": press **Build programs** and read the red message in the log box.
- Units: all quantities are dimensionless simulation units (box side L = 1, time = step x 0.001).
