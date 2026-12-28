#!/usr/bin/env python3
"""compare_forces.py -- side-by-side comparison of the four force laws on IDENTICAL initial conditions.

Inputs (produced by nbody_fixed, same --seed, same -n, same --steps):
    <dir>/<prefix><force>.txt   positions  (first line: N L nframes-1, then N lines "x y z" per frame)
    <dir>/<prefix><force>.csv   diagnostics (step,time,ke,pe,etot,px,py,pz,pnorm,mean_r,rg,vrms,mean_nn)
for force in gravitational, assist, coulomb, repulsive.

Outputs:
    <out>_grid.gif       animated 2x2 comparison (colour = speed) + live metric curves
    <out>_snapshots.png  t=0 / middle / end for all four forces (poster/paper figure)
    <out>_metrics.png    mean radius, rms speed, nearest-neighbour distance vs time

Units: simulation units. Lengths in box side L = 1, time t = step * dt (dimensionless).

Example:
    for f in gravitational assist coulomb repulsive; do
      ./nbody_omp -n 300 --steps 1000 --force $f --out run/w_$f.txt --diag run/w_$f.csv; done
    python3 compare_forces.py --dir run --prefix w_ --stride 10
"""
import argparse, csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

FORCES = [
    ("gravitational", "Gravity (attractive)", "#1f77b4"),
    ("assist", "Gravity + repulsive core", "#2ca02c"),
    ("coulomb", "Coulomb (+/- charges)", "#d62728"),
    ("repulsive", "Pure repulsion", "#9467bd"),
]


def load_positions(path):
    raw = np.loadtxt(path)
    n, L = int(raw[0, 0]), float(raw[0, 1])
    frames = (raw.shape[0] - 1) // n
    return raw[1:1 + frames * n].reshape(frames, n, 3), L


def load_diag(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def speeds(pos, dt_frame):
    v = np.zeros(pos.shape[:2])
    v[1:] = np.linalg.norm(np.diff(pos, axis=0), axis=2) / dt_frame
    v[0] = v[1]
    return v


def setup_3d(ax, L, title):
    ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_zlim(0, L)
    ax.set_xlabel("x (L)", fontsize=7, labelpad=-4); ax.set_ylabel("y (L)", fontsize=7, labelpad=-4)
    ax.set_zlabel("z (L)", fontsize=7, labelpad=-4)
    ax.tick_params(labelsize=6, pad=-3)
    ax.set_title(title, fontsize=9)
    ax.view_init(elev=20, azim=35)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="."); ap.add_argument("--prefix", default="w_")
    ap.add_argument("--dt", type=float, default=0.001, help="time step used in the simulation")
    ap.add_argument("--save-every", type=int, default=1, help="--save-every used in the simulation")
    ap.add_argument("--stride", type=int, default=10, help="use every k-th saved frame in the GIF")
    ap.add_argument("--fps", type=int, default=15); ap.add_argument("--out", default="forces")
    a = ap.parse_args()

    data = {}
    for key, _, _ in FORCES:
        pos, L = load_positions(os.path.join(a.dir, f"{a.prefix}{key}.txt"))
        diag = load_diag(os.path.join(a.dir, f"{a.prefix}{key}.csv"))
        data[key] = dict(pos=pos, diag=diag, spd=speeds(pos, a.dt * a.save_every))
    n = data["gravitational"]["pos"].shape[1]
    nf = min(d["pos"].shape[0] for d in data.values())
    t_frame = np.arange(nf) * a.dt * a.save_every
    vmax = np.percentile(np.concatenate([d["spd"][:nf].ravel() for d in data.values()]), 98)

    # ------------------------------------------------------------------ metrics.png
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    for key, label, col in FORCES:
        d = data[key]["diag"]
        axs[0].plot(d["time"], d["mean_r"], color=col, label=label)
        axs[1].plot(d["time"], d["vrms"], color=col, label=label)
        axs[2].plot(d["time"], d["mean_nn"], color=col, label=label)
    for ax, yl in zip(axs, ["mean distance from centre of mass (L)", "rms speed (L / time unit)",
                            "mean nearest-neighbour distance (L)"]):
        ax.set_xlabel("time t = step x dt (simulation units)"); ax.set_ylabel(yl, fontsize=8); ax.grid(alpha=.3)
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Force laws compared on identical initial conditions (N = {n})", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{a.out}_metrics.png", dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ snapshots.png
    picks = [0, nf // 2, nf - 1]
    fig = plt.figure(figsize=(12, 9))
    for r, fi in enumerate(picks):
        for c, (key, label, _) in enumerate(FORCES):
            ax = fig.add_subplot(3, 4, r * 4 + c + 1, projection="3d")
            p = data[key]["pos"][fi]
            ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=data[key]["spd"][fi], cmap="viridis", vmin=0, vmax=vmax, s=6)
            setup_3d(ax, L, f"{label}\nt = {t_frame[fi]:.2f}")
    fig.tight_layout(); fig.savefig(f"{a.out}_snapshots.png", dpi=130); plt.close(fig)

    # ------------------------------------------------------------------ grid.gif
    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05])
    scs, axes3 = {}, {}
    for idx, (key, label, _) in enumerate(FORCES):
        ax = fig.add_subplot(gs[idx // 2, idx % 2], projection="3d")
        p = data[key]["pos"][0]
        scs[key] = ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=data[key]["spd"][0], cmap="viridis", vmin=0, vmax=vmax, s=7)
        setup_3d(ax, L, label); axes3[key] = ax
    cb = fig.colorbar(scs["gravitational"], ax=list(axes3.values()), shrink=0.6, pad=0.01)
    cb.set_label("particle speed (L / time unit)", fontsize=8)
    axm = [fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2])]
    for key, label, col in FORCES:
        d = data[key]["diag"]
        axm[0].plot(d["time"], d["mean_r"], color=col, label=label)
        axm[1].plot(d["time"], d["vrms"], color=col)
    axm[0].set_ylabel("mean distance from\ncentre of mass (L)", fontsize=8)
    axm[1].set_ylabel("rms speed (L / time unit)", fontsize=8)
    for ax in axm:
        ax.set_xlabel("t (simulation units)", fontsize=8); ax.grid(alpha=.3); ax.tick_params(labelsize=7)
    axm[0].legend(fontsize=6)
    vl = [ax.axvline(0, color="k", lw=1) for ax in axm]
    sup = fig.suptitle("", fontsize=11)
    idxs = list(range(0, nf, a.stride))

    def update(k):
        fi = idxs[k]
        for key, _, _ in FORCES:
            p = data[key]["pos"][fi]
            scs[key]._offsets3d = (p[:, 0], p[:, 1], p[:, 2]); scs[key].set_array(data[key]["spd"][fi])
        for v in vl: v.set_xdata([t_frame[fi], t_frame[fi]])
        sup.set_text(f"N = {n} particles, same initial conditions for every force   |   t = {t_frame[fi]:.3f}")
        return []

    anim = FuncAnimation(fig, update, frames=len(idxs), blit=False)
    anim.save(f"{a.out}_grid.gif", writer=PillowWriter(fps=a.fps), dpi=80)
    print("wrote", f"{a.out}_grid.gif", f"{a.out}_snapshots.png", f"{a.out}_metrics.png")


if __name__ == "__main__":
    main()
