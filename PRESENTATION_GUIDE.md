# N-body Parallel Lab — presentation and study guide

This guide is based on the code in this folder. It describes the current
dashboard and corrected CPU simulation; it does not claim that this folder
contains a working CUDA implementation.

## The project in one sentence

**N-body Parallel Lab is a local web dashboard for running a 3D particle
simulation in C++, comparing four force laws from reproducible initial
conditions, and exploring serial, OpenMP, MPI, and hybrid CPU execution.**

## A 5–7 minute presentation

Use this as a speaking outline rather than memorizing it word for word.

### 1. Problem and motivation — about 45 seconds

> “An N-body simulation models how a collection of particles changes under
> pairwise interactions. It is a useful parallel-computing problem because
> computing the force on every particle requires checking its interaction with
> every other particle. In this direct method, one simulation step therefore
> takes roughly O(N²) work. I wanted to make both the particle behavior and the
> costs of different CPU parallel models visible.”

Be clear that this is a **teaching/experimental simulation in dimensionless
units**, not a precision astrophysics or electrostatics package.

### 2. What we built — about 45 seconds

> “The numerical engine is C++17. A small Python server builds and launches
> that engine on the same computer. The browser is the control and
> visualization layer: it can show one run, compare all four force laws,
> inspect diagnostic curves, and run CPU benchmarks. The browser does not
> calculate the particle forces.”

Point to the four dashboard tabs: **Run & watch**, **Compare all forces**,
**Benchmark**, and **Help**. The server listens on localhost; this is not a
hosted web service.

### What actually happens when you press Run

Follow this chain to explain the program without getting lost in the files:

1. **You choose a workload in the page.** The controls specify the execution
   model, particle count, step count, random seed, force law, wall setting,
   thread/process counts, and how often to save a frame.
2. **The browser sends settings to the local Python server.** The server checks
   the values, chooses the right executable, and starts it as a child process.
   The browser is not computing the physics.
3. **The C++ program creates the initial state.** A seeded random-number
   generator produces positions, velocities, masses, and charges. The same
   seed reproduces the same positions, velocities, and masses. Coulomb uses
   the generated +/- charges; pure repulsion sets every charge to +1. The
   initial net momentum is removed.
4. **C++ repeatedly calculates forces and advances the particles.** Each step
   updates velocities and positions, optionally reflects particles at the box
   wall, and recalculates acceleration for the next step.
5. **The program writes two kinds of output.** The trajectory file stores
   positions at selected frames. The diagnostic CSV stores measurements such
   as energy, momentum, mean radius, RMS speed, and nearest-neighbour distance.
6. **The server prepares the trajectory for display.** It converts saved
   positions into a compact float32 binary file, then sends the metrics and
   file location back to the page.
7. **The browser animates and plots the returned data.** It draws the points
   and charts locally; playback changes which saved frame is displayed. It
   does not rerun the simulation when you drag the timeline.

The source files follow this chain: controls and drawing in `index.html` →
request handling, compilation, and process launch in `server.py` → numerical
work and output in `nbody_fixed.cpp` → returned trajectory/diagnostics → 3D
view and charts in `index.html`.

### 3. How one simulation step works — about 60 seconds

> “For each particle, the solver sums the contributions from all other
> particles. It uses softened distances so the force does not diverge when
> particles get very close. Then it advances motion with a kick-drift-kick
> leapfrog step: a half velocity update, a position update, a new force
> calculation, and the second half velocity update. Optional box walls reflect
> particles at the boundary.”

The implementation uses **owner-computes**: a worker calculates and writes
acceleration only for its own particles. This avoids threads racing to update a
shared neighbour's acceleration. Every particle still considers every other
particle, so the direct force calculation remains O(N²) per step.

#### The force calculation in plain language

For particles at positions **rᵢ** and **rⱼ**, define displacement
**d = rⱼ − rᵢ** and softened squared distance **s² = d·d + ε²**. The common
distance factor is **d / (s²)^(3/2)**. The small softening value ε prevents a
near-zero separation from producing an unbounded acceleration. The coupling is
scaled by **κ = g/N**.

- **Gravity:** add **κ mⱼ d / (s²)^(3/2)** to particle i's acceleration. It points
  toward j.
- **Gravity + core:** use the gravity term outside radius `rc`; inside `rc`,
  reverse it and multiply its coefficient by 3, creating short-range
  repulsion.
- **Coulomb:** use the charge product `qᵢqⱼ` and divide by particle i's mass.
  The sign makes like charges repel and unlike charges attract.
- **Pure repulsion:** treat all charges as +1, so every pair repels.

These are softened, dimensionless demonstration equations. Explain their
signs and units as implemented; do not substitute an equation from an older
version of the project.

#### One time step, expanded

1. Each process (or the serial program) applies a half-step velocity update
   to its owned particle range using the current acceleration.
2. It moves that range using the half-step velocities.
3. If walls are enabled, a coordinate that passes a box boundary is reflected
   and the matching velocity component is reversed.
4. MPI ranks exchange updated positions. Serial and OpenMP use the same shared
   process state, so they do not need this MPI exchange. Each MPI rank has a
   copy of the global state in this implementation; it owns the updates for
   its block and then participates in an all-gather.
5. Each process calculates the new acceleration for its owned particles by
   summing the contribution from all N−1 other particles. OpenMP threads
   parallelize this force loop within the process.
6. Each process applies the second half-step velocity update to its range.

This is kick-drift-kick (leapfrog). With N particles, the force sum costs about
N×(N−1) pair contributions per step. It is intentionally the direct method,
not a tree or fast-multipole approximation.

#### Exactly where the parallel work happens

- **Serial:** one process owns all N particles and computes the acceleration
  for each particle.
- **OpenMP:** the `accel_range` force loop uses `parallel for schedule(static)`
  across its owned particle indices. Threads share the process's arrays, but
  each iteration writes to a different particle's acceleration. The explicit
  position/velocity update loops in the time-step code are serial within that
  process; do not claim every line is threaded.
- **MPI:** ranks split the N particle indices into contiguous, near-equal
  blocks. Each rank holds the global arrays, updates its own block, and
  `MPI_Allgatherv` makes the updated positions available to all ranks before
  the next force calculation. This simple replicated-state design communicates
  each step and consumes more memory per rank than a distributed-domain
  design.
- **Hybrid:** combines those two levels: MPI ranks own blocks, then OpenMP
  threads share each rank's arrays and parallelize its force loop.

When describing scaling, mention both the benefit and the limit: the dominant
all-pairs force loop can run in parallel, but MPI communication and the
remaining serial work still cost time. This is why “more workers” does not
guarantee a proportional speedup.

### 4. Four force laws — about 60 seconds

Use the comparison tab or the supplied figures to explain the qualitative
differences:

- **Gravity:** attractive; particles tend to gather.
- **Gravity + repulsive core (`assist`):** attractive at longer distance, but
  repulsive inside a short-range core.
- **Coulomb:** particles have positive or negative charges; like signs repel
  and unlike signs attract.
- **Pure repulsion:** all particles repel and tend to spread through the box.

> “The comparison uses the same seed, so each force law starts with the same
> positions, velocities, and masses. The charge assignment is randomized for
> Coulomb, while pure repulsion deliberately gives every particle the same
> charge. That makes the force law the main changed variable.”

For the supplied comparison images, the title indicates **N = 2000**. They
illustrate force-law behavior and metrics; they are **not a parallel speedup
result**. Do not quote a speedup or execution time from those plots.

### 5. Parallel models and the benchmark — about 75 seconds

> “Serial is the reference. OpenMP uses multiple threads in shared memory.
> MPI splits the particle ownership among processes and gathers updated
> positions at each step. Hybrid combines MPI processes with OpenMP threads
> inside each process. The MPI work is split into nearly equal contiguous
> blocks because each particle has the same all-neighbours calculation.”

#### How to compare OpenMP, MPI, and hybrid fairly

There are **two different comparisons** in this app:

- **Compare all forces** changes the force law and uses the same CPU execution
  model/settings for the four runs. It answers: “How does the simulated
  particle behavior change when the interaction law changes?”
- **Benchmark (speedup)** changes the CPU execution model while holding the
  workload constant. It answers: “How does runtime change with threads or
  processes?”

For a fair comparison in the Benchmark tab:

1. Choose one particle count, one step count, one force law, and one machine.
   Keep these unchanged across the benchmark rows.
2. Select OpenMP, MPI, and Hybrid. The app automatically adds a serial
   one-worker baseline for every selected particle count.
3. Compare the same **total worker counts**. OpenMP uses W threads; MPI uses W
   processes; Hybrid uses 2 MPI processes × W/2 OpenMP threads, so Hybrid is
   only planned for even W. For example, compare 4 OpenMP threads, 4 MPI
   processes, and Hybrid 2×2.
4. Use the same number of steps and force law for each. Keep the random seed
   fixed (the app uses the same seed for each run), choose at least 3 repeats,
   and avoid running other heavy work on the computer.
5. Use the chart's particle-count selector to inspect one N at a time. Switch
   between **Speedup** and **Efficiency**; point labels show the measured
   values, and hovering/tapping a point shows its mean total time ± standard
   deviation. The speedup axis starts at the serial 1× baseline so differences
   are easier to see. The ideal-scaling reference is optional: diagonal for
   speedup, 100% horizontal for efficiency. The table still contains every N.
6. Compare the measured values, not just line positions. Real performance can
   be lower than ideal because threads/processes have overhead and MPI must
   communicate.

The benchmark suppresses trajectory output so disk-writing cost does not
dominate this CPU-scaling comparison. This means benchmark timing is not the
same as timing an animated Run & watch session. MPI on one laptop demonstrates
process and communication overhead; it does not demonstrate a multi-node
cluster.

For presenting results, record the machine/CPU, compiler and build mode,
particle count, steps, force, worker configuration, repeat count, and mean ±
standard deviation. Do not compare a one-off run from an old log against a
new benchmark, or compare different particle counts as if they were the same
workload.

In the benchmark tab, explain:

- **Speedup** compares the serial total time with the parallel total time for
  the same workload. A speedup above 1 means the measured parallel run was
  faster.
- The solver reports **calculation**, **communication**, **writing**, and
  **diagnostic** time separately. These help explain where time goes.
- Treat these as timing views, not necessarily disjoint buckets: the current
  `calc_s` timer includes the per-step MPI gather, while `comm_s` also counts
  gather time explicitly. `total_s` is the overall elapsed time; do not add
  these columns together as if they were non-overlapping.
- A fair comparison keeps particle count, steps, force, machine, and compiler
  settings fixed. Repeats are better than a single run; close other demanding
  applications and do not over-interpret small differences.
- Runtime grows approximately with **N² × number of steps**, so benchmark
  settings should be increased gradually.

Avoid presenting old or unverified timing tables as new measurements. The
dashboard benchmark is the appropriate place to generate fresh, comparable
CPU measurements.

### 6. Close — about 30 seconds

> “The main result is a working path from a clear numerical model to a
> reproducible experiment: the same initial state can be run under different
> forces and CPU parallel models, and the dashboard makes both behavior and
> timing visible. The next steps would be to repeat benchmarks on documented
> hardware and validate performance and numerical behavior more extensively.”

## Suggested live demo

Do this before class, including checking that the browser and compiler work.

1. From this folder, start the server with `python3 server.py`.
2. Open the local URL printed by the server (normally `http://localhost:8000`).
3. Click **Build programs** and wait for the log to show which targets built.
   MPI and hybrid are available only if an MPI compiler/runtime is installed.
4. In **Run & watch**, use a modest run (for example, 300 particles, 500–1000
   steps, OpenMP with 2 or 4 threads). Rotate and zoom the cloud, hover a
   particle to reveal its coordinates/speed, and point out that colour
   represents speed.
5. Use **Compare all forces** to show the same-starting-state comparison and
   the mean-radius / RMS-speed charts.
6. If time permits, show a **pre-run** benchmark table. A manageable example is
   one particle count (500), one force, 200 steps, workers 2 and 4, and 3
   repeats, with OpenMP/MPI/Hybrid selected. The app adds the serial baseline.
   Run it before class; do not start a large benchmark sweep during a short
   presentation.
7. Stop the server with Ctrl+C when finished.

If the live demo is unreliable, use screenshots or the existing images as
illustrations and say what they show. Do not imply that a screenshot is a
fresh benchmark.

## What the supplied figures mean

- `runs/<run-id>/forces_snapshots.png` shows 3D particle positions at several
  times for the four force laws; colour represents speed.
- `runs/<run-id>/forces_metrics.png` plots mean distance from the centre of
  mass, RMS speed, and mean nearest-neighbour distance over simulation time.
- `runs/<run-id>/forces_grid.gif` animates the four cases alongside selected
  metric curves.
- The displayed time and distance are **simulation units**, not seconds or
  metres. The attached comparison is labelled N = 2000. It demonstrates
  particle behavior, not serial-versus-parallel performance.

## Project map: what to read and what can wait

Read in this order; you do not need to understand every line before presenting.

| File | Why it matters | Focus on |
| --- | --- | --- |
| `README.md` | Quick setup and requirements | Starting the app; available tabs and models |
| `nbody_fixed.cpp` | Simulation and numerical method | `Params` and `Force`; `accel_range`; `pair_pe`; `diagnostics`; `main` time loop; `RESULT` timing output |
| `server.py` | How the dashboard invokes C++ | `do_build`; `command`; `do_run`; `do_bench`; HTTP routes |
| `index.html` | Dashboard and visualization | UI tabs; model/force descriptions; run/compare/benchmark handlers |
| `compare_forces.py` | Offline report figure generation | CSV/trajectory inputs; metrics, snapshots, GIF |
| `.gitignore` | Generated files excluded from source tracking | `bin/`, `runs/`, Python cache |

### Files that are usually generated, not source to study

- `bin/`: compiled executables created by the dashboard's build step. They
  depend on the local compiler and may need rebuilding.
- `runs/`: generated trajectories, diagnostics, converted display data, and
  figures from past runs. Useful outputs, but not the implementation.
- `__pycache__/`: Python bytecode cache; not project logic.

You can ignore those folders while learning the design. **Do not delete them
before the presentation**: existing runs or executables may be useful for a
demo, and they are not evidence of a problem. If you later want a clean copy,
keep the source files above and make a backup before removing generated data.

## Technical facts to remember

- Default corrected-solver settings include N=300, 1000 steps, seed 42,
  `dt=0.001`, `g=10`, `eps=0.02`, `rc=0.08`, `v0=0.3`, and reflecting walls.
  Dashboard controls can override some settings; quote the settings actually
  used for your run.
- The solver uses dimensionless units; the box side is L=1. Do not label axes
  as SI metres or seconds.
- Softening regularizes close encounters. It does not make this a complete
  physical model.
- MPI requires position exchange each step; that communication can limit
  scaling. On a single computer it demonstrates MPI behavior, not distributed
  cluster performance.
- The web app supports **serial, OpenMP, MPI, and hybrid CPU runs**. It does not
  build or run CUDA.
- The four-force figures and CPU benchmark answer different questions:
  force figures compare **models of interaction**; benchmarks compare
  **execution strategies**.
- The initial cloud is generated inside the box, with randomized velocities
  and masses around 1. The code subtracts the centre-of-mass velocity so the
  initial total momentum is approximately zero.
- Diagnostics include kinetic/potential/total energy, momentum, mean distance
  from the centre of mass, radius of gyration, RMS speed, and mean
  nearest-neighbour distance. They describe a run; they do not prove by
  themselves that the numerical model is physically exact.
- The corrected CPU implementation calculates each particle's acceleration
  independently. This avoids cross-particle writes but evaluates both
  directions of a pair instead of calculating a symmetric pair only once.
  That is a deliberate trade-off for simpler thread/process ownership.

## Where a Google Colab GPU run fits

The current dashboard and `nbody_fixed.cpp` are CPU-only. An older CUDA
prototype elsewhere in the larger project is not built or validated by this
dashboard, so it is not a valid GPU benchmark to present as-is.

The separate [`nbody_gpu_colab.ipynb`](./nbody_gpu_colab.ipynb) notebook
implements the four same force equations in PyTorch and compares its CPU and
CUDA backends with the same generated arrays. Select a Colab runtime with a
GPU, run it top-to-bottom, and require the short CPU/GPU parity checks to pass
before using its timing chart.

This is an additional execution-model comparison—not a fifth force law. The
notebook uses NumPy initialization rather than the C++ `mt19937_64` generator,
and PyTorch rather than the dashboard's C++ backend. Do not compare its CPU/GPU
times directly with dashboard serial/OpenMP/MPI results. Its compute-only GPU
times exclude host-to-device transfer, which is measured separately. Present
actual GPU numbers only after running the notebook on the chosen Colab
accelerator and recording that accelerator and the run settings.

## Likely questions and concise answers

**Why does the computation grow quickly with particle count?**

Each of N particles checks approximately N−1 others per step, giving
O(N²) force work per step and O(N² × steps) over a run.

**How do you avoid a race in the force calculation?**

Each worker owns a particle's acceleration output and does not write to the
other particles' acceleration values.

**What is the difference between OpenMP and MPI here?**

OpenMP shares memory among threads in one process. MPI uses processes with
separate memory and communicates updated positions. Hybrid uses both.

**Why compare the forces from the same initial conditions?**

It reduces one source of variation, making it easier to attribute visible
differences to the chosen force law.

**What does a speedup of 2 mean?**

For the same measured workload and machine, the parallel total time was about
half the serial total time. It is an experimental result, not a guarantee for
all workloads or computers.

**Why might reported efficiency be above 100%?**

Efficiency is speedup divided by worker count. A value above 100% can result
from timing noise, cache effects, or an unstable serial baseline, especially
with small workloads or too few repeats. It is a signal to rerun and report
the spread, not evidence of a guaranteed superlinear speedup.

**Are these real astronomical/electrostatic units?**

No. They are dimensionless simulation units chosen to make the demonstration
and comparisons practical.

**Does the dashboard use CUDA?**

No. This dashboard builds serial/OpenMP/MPI/hybrid CPU versions. Do not claim
GPU results from this application.

## One-minute pre-presentation checklist

- [ ] Start the server and open the dashboard once.
- [ ] Build the CPU programs; check whether MPI is available.
- [ ] Do one small run and one four-force comparison.
- [ ] Save/open the figures you plan to show; confirm the N and time labels.
- [ ] If showing benchmark numbers, record machine, settings, repeats, and
  whether you are quoting total or calculation time.
- [ ] Keep the central story simple: **pairwise work → parallel strategies →
  observable behavior and measured cost**.
