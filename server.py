#!/usr/bin/env python3
"""server.py -- local web app for the N-body project (Python standard library only).

Start:   python3 server.py          then open  http://localhost:8000
Options: --port 8000  --no-browser

It compiles nbody_fixed.cpp into four programs (serial / OpenMP / MPI / hybrid), runs them with the
settings you choose in the browser, and sends the trajectories back for display. Everything runs on
YOUR machine; the server only listens on 127.0.0.1.
"""
import argparse, http.server, json, os, re, shutil, socketserver, subprocess, sys, threading, time, uuid, webbrowser
from array import array

ROOT = os.path.dirname(os.path.abspath(__file__))
BIN, RUNS = os.path.join(ROOT, "bin"), os.path.join(ROOT, "runs")
SRC = os.path.join(ROOT, "nbody_fixed.cpp")
FORCES = ["gravitational", "assist", "coulomb", "repulsive"]
DT = 0.001
JOBS, LOCK = {}, threading.Lock()
os.makedirs(BIN, exist_ok=True); os.makedirs(RUNS, exist_ok=True)


def find(names, extra=()):
    for n in names:
        p = shutil.which(n)
        if p: return p
    for d in list(extra) + ["/usr/lib64/openmpi/bin", "/usr/lib/x86_64-linux-gnu/openmpi/bin", "/usr/local/bin"]:
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p): return p
    return None


CXX = find(["g++", "clang++"])
MPICXX = find(["mpicxx", "mpic++"])
MPIRUN = find(["mpirun", "mpiexec"])
CORES = os.cpu_count() or 1
BINS = {"serial": "nbody_serial", "openmp": "nbody_omp", "mpi": "nbody_mpi", "hybrid": "nbody_hybrid"}


def binpath(model): return os.path.join(BIN, BINS[model])


def info():
    return {"cxx": CXX, "mpicxx": MPICXX, "mpirun": MPIRUN, "cores": CORES, "dt": DT, "forces": FORCES,
            "built": {m: os.path.exists(binpath(m)) for m in BINS}, "src": os.path.exists(SRC),
            "numpy_mpl": _has_plot_libs()}


def _has_plot_libs():
    try:
        import numpy, matplotlib, PIL  # noqa
        return True
    except Exception:
        return False


# ----------------------------------------------------------------- jobs
def new_job():
    jid = uuid.uuid4().hex[:8]
    with LOCK: JOBS[jid] = {"status": "running", "log": "", "result": None, "cancel": False}
    return jid


def log(jid, msg):
    with LOCK: JOBS[jid]["log"] += msg + "\n"


def start(fn, *args):
    jid = new_job()

    def wrap():
        try:
            res = fn(jid, *args)
            with LOCK: JOBS[jid]["result"] = res; JOBS[jid]["status"] = "done"
        except Exception as e:  # report errors to the browser
            log(jid, "ERROR: %s" % e)
            with LOCK: JOBS[jid]["status"] = "error"
    threading.Thread(target=wrap, daemon=True).start()
    return jid


def ci(v, lo, hi, d):
    try: return max(lo, min(hi, int(v)))
    except Exception: return d


# ----------------------------------------------------------------- build
def do_build(jid):
    if not CXX: raise RuntimeError("No C++ compiler found. Install one: sudo dnf install gcc-c++")
    flags = ["-O3", "-march=native", "-std=c++17"]
    targets = [("serial", CXX, flags), ("openmp", CXX, flags + ["-fopenmp"])]
    if MPICXX:
        targets += [("mpi", MPICXX, flags + ["-DUSE_MPI"]), ("hybrid", MPICXX, flags + ["-DUSE_MPI", "-fopenmp"])]
    else:
        log(jid, "MPI compiler (mpicxx) not found -> MPI and hybrid disabled. Fedora: sudo dnf install openmpi openmpi-devel")
    for name, cc, fl in targets:
        log(jid, "building %s ..." % name)
        r = subprocess.run([cc] + fl + [SRC, "-o", binpath(name)], capture_output=True, text=True)
        if r.returncode: log(jid, "  FAILED:\n" + r.stderr[-1500:])
        else: log(jid, "  ok")
    return info()


# ----------------------------------------------------------------- running a simulation
def mpi_flags(ranks, threads, hybrid):
    f = []
    if os.geteuid() == 0: f.append("--allow-run-as-root")
    if ranks * (threads if hybrid else 1) > CORES: f.append("--oversubscribe")
    if hybrid: f += ["--bind-to", "none"]
    return f


def command(p, outpath, diagpath, no_out=False):
    m = p["model"]
    args = ["-n", str(p["n"]), "--steps", str(p["steps"]), "--force", p["force"], "--seed", str(p["seed"]),
            "--save-every", str(p["save_every"]), "--diag-every", str(p["diag_every"]), "--walls", str(p["walls"]),
            "--diag", diagpath]
    args += ["--no-out"] if no_out else ["--out", outpath]
    if m == "serial": return [binpath(m)] + args
    if m == "openmp": return [binpath(m)] + args + ["--threads", str(p["threads"])]
    if not MPIRUN: raise RuntimeError("mpirun not found")
    if m == "mpi": return [MPIRUN] + mpi_flags(p["ranks"], 1, False) + ["-n", str(p["ranks"]), binpath(m)] + args
    return ([MPIRUN] + mpi_flags(p["ranks"], p["threads"], True) + ["-n", str(p["ranks"]), binpath(m)] + args
            + ["--threads", str(p["threads"])])


def clean(d):
    model = d.get("model", "openmp")
    if model not in BINS: model = "openmp"
    force = d.get("force", "gravitational")
    if force not in FORCES: force = "gravitational"
    steps = ci(d.get("steps"), 1, 5000, 1000)
    return {"model": model, "force": force, "n": ci(d.get("n"), 2, 6000, 300), "steps": steps,
            "seed": ci(d.get("seed"), 0, 10 ** 6, 42), "save_every": ci(d.get("save_every"), 1, steps, 10),
            "diag_every": 10, "walls": 1 if str(d.get("walls", 1)) != "0" else 0,
            "threads": ci(d.get("threads"), 1, 64, 4), "ranks": ci(d.get("ranks"), 1, 64, 2)}


def parse_result(text):
    for line in text.splitlines():
        if line.startswith("RESULT,"):
            return {k: (float(v) if re.fullmatch(r"[0-9.eE+-]+", v) else v)
                    for k, v in (kv.split("=") for kv in line.split(",")[1:])}
    return None


def run_env(p):
    e = dict(os.environ)
    if MPIRUN:
        mpi_bin = os.path.dirname(os.path.realpath(MPIRUN))
        path = e.get("PATH", "").split(os.pathsep)
        if mpi_bin not in path:
            e["PATH"] = os.pathsep.join([mpi_bin] + path)
    e["OMP_NUM_THREADS"] = str(p["threads"]); e["OMP_PLACES"] = "cores"; e["OMP_PROC_BIND"] = "close"
    if p["model"] == "hybrid": e.pop("OMP_PROC_BIND"); e.pop("OMP_PLACES")
    return e


def do_run(jid, d, group=None):
    p = clean(d)
    if not os.path.exists(binpath(p["model"])): raise RuntimeError("program for '%s' is not built yet: press 'Build programs'" % p["model"])
    gid = group if group and re.fullmatch(r"[a-z0-9]{3,20}", group) else "r" + uuid.uuid4().hex[:8]
    rd = os.path.join(RUNS, gid); os.makedirs(rd, exist_ok=True)
    stem = "w_" + p["force"]
    txt, csvp, binf = [os.path.join(rd, stem + e) for e in (".txt", ".csv", ".bin")]
    cmd = command(p, txt, csvp)
    log(jid, "running %s: N=%d, %d steps, force=%s ..." % (p["model"], p["n"], p["steps"], p["force"]))
    r = subprocess.run(cmd, capture_output=True, text=True, env=run_env(p), timeout=3600)
    if r.returncode: raise RuntimeError("program failed:\n" + (r.stderr or r.stdout)[-1500:])
    res = parse_result(r.stdout)
    log(jid, "simulation finished, converting output ...")
    with open(txt) as f:
        h = f.readline().split(); n, L = int(h[0]), float(h[1])
        arr = array("f", map(float, f.read().split()))
    frames = len(arr) // (3 * n)
    arr = arr[:frames * 3 * n]
    with open(binf, "wb") as f: arr.tofile(f)
    if not group: os.remove(txt)
    diag = {}
    with open(csvp) as f:
        hdr = f.readline().strip().split(",")
        cols = list(zip(*[list(map(float, l.strip().split(","))) for l in f if l.strip()]))
    for k, c in zip(hdr, cols): diag[k] = list(c)
    return {"run_id": gid, "force": p["force"], "model": p["model"], "n": n, "L": L, "frames": frames, "dt": DT,
            "save_every": p["save_every"], "params": p, "result": res, "diag": diag,
            "bin_url": "/runs/%s/%s.bin" % (gid, stem)}


# ----------------------------------------------------------------- benchmark
def do_bench(jid, d):
    base = clean(d)
    ns = [ci(x, 2, 6000, 500) for x in d.get("ns", [500])][:6]
    ws = sorted({ci(x, 1, 64, 1) for x in d.get("workers", [1, 2, 4])})[:10]
    models = [m for m in d.get("models", ["openmp"]) if m in ("openmp", "mpi", "hybrid")]
    reps = ci(d.get("reps"), 1, 10, 3)
    base.update({"steps": ci(d.get("steps"), 10, 3000, 200), "force": base["force"], "diag_every": 100000})
    plan = []
    for n in ns:
        plan += [("serial", n, 1, 1, 1, r) for r in range(reps)]
        for m in models:
            for w in ws:
                if m == "hybrid":
                    if w < 2 or w % 2: continue
                    plan += [(m, n, w, 2, w // 2, r) for r in range(reps)]
                else:
                    plan += [(m, n, w, w if m == "mpi" else 1, w if m == "openmp" else 1, r) for r in range(reps)]
    rows = []
    for i, (m, n, w, rk, th, rep) in enumerate(plan):
        if JOBS[jid]["cancel"]: log(jid, "cancelled"); break
        p = dict(base, model=m, n=n, ranks=rk, threads=th, save_every=base["steps"])
        if not os.path.exists(binpath(m)): log(jid, "skip %s (not built)" % m); continue
        r = subprocess.run(command(p, "", os.devnull, no_out=True), capture_output=True, text=True, env=run_env(p), timeout=3600)
        res = parse_result(r.stdout)
        if r.returncode or not res: log(jid, "run failed: %s" % (r.stderr or r.stdout)[-300:]); continue
        rows.append({"model": m, "n": n, "workers": w, "ranks": rk, "threads": th, "rep": rep, "calc_s": res["calc_s"],
                     "comm_s": res["comm_s"], "total_s": res["total_s"]})
        log(jid, "[%d/%d] %s N=%d workers=%d rep=%d  %.3fs" % (i + 1, len(plan), m, n, w, rep + 1, res["total_s"]))
        with LOCK: JOBS[jid]["result"] = {"rows": rows, "partial": True}
    return {"rows": rows, "steps": base["steps"], "force": base["force"], "cores": CORES}


# ----------------------------------------------------------------- report (GIF / PNG)
def do_report(jid, d):
    gid = d.get("group", "")
    if not re.fullmatch(r"[a-z0-9]{3,20}", gid): raise RuntimeError("bad group")
    rd = os.path.join(RUNS, gid)
    cmd = [sys.executable, os.path.join(ROOT, "compare_forces.py"), "--dir", rd, "--prefix", "w_", "--dt", str(DT),
           "--save-every", str(ci(d.get("save_every"), 1, 5000, 10)), "--stride", str(ci(d.get("stride"), 1, 100, 2)),
           "--fps", str(ci(d.get("fps"), 5, 30, 15)), "--out", os.path.join(rd, "forces")]
    log(jid, "rendering GIF and figures (can take a minute) ...")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode: raise RuntimeError(r.stderr[-1500:])
    return {"files": ["/runs/%s/forces_%s" % (gid, s) for s in ("grid.gif", "snapshots.png", "metrics.png")]}


# ----------------------------------------------------------------- HTTP
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)): body = json.dumps(body).encode()
        elif isinstance(body, str): body = body.encode()
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self.send(200, open(os.path.join(ROOT, "index.html"), "rb").read(), "text/html; charset=utf-8")
        if path == "/api/info": return self.send(200, info())
        if path.startswith("/api/job/"):
            with LOCK: j = dict(JOBS.get(path.split("/")[-1], {"status": "error", "log": "unknown job", "result": None}))
            return self.send(200, j)
        m = re.fullmatch(r"/runs/([a-z0-9]{3,20})/([A-Za-z0-9_.-]+)", path)
        if m:
            fp = os.path.join(RUNS, m.group(1), m.group(2))
            if os.path.isfile(fp):
                ct = {"gif": "image/gif", "png": "image/png", "bin": "application/octet-stream"}.get(fp.rsplit(".", 1)[-1], "text/plain")
                return self.send(200, open(fp, "rb").read(), ct)
        self.send(404, {"error": "not found"})

    def do_POST(self):
        try: d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except Exception: return self.send(400, {"error": "bad json"})
        path = self.path.split("?")[0]
        if path == "/api/build": return self.send(200, {"job": start(do_build)})
        if path == "/api/run": return self.send(200, {"job": start(do_run, d, d.get("group"))})
        if path == "/api/bench": return self.send(200, {"job": start(do_bench, d)})
        if path == "/api/report": return self.send(200, {"job": start(do_report, d)})
        if path.startswith("/api/cancel/"):
            with LOCK:
                j = JOBS.get(path.split("/")[-1])
                if j: j["cancel"] = True
            return self.send(200, {"ok": True})
        self.send(404, {"error": "not found"})


class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8000); ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    print("C++ compiler :", CXX or "NOT FOUND (sudo dnf install gcc-c++)")
    print("MPI compiler :", MPICXX or "not found (MPI/hybrid disabled; sudo dnf install openmpi openmpi-devel)")
    print("mpirun       :", MPIRUN or "not found")
    print("CPU threads  :", CORES)
    url = "http://localhost:%d" % a.port
    print("\nOpen %s in your browser.  Press Ctrl+C here to stop.\n" % url)
    if not a.no_browser: threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try: Srv(("127.0.0.1", a.port), H).serve_forever()
    except KeyboardInterrupt: print("\nbye")
