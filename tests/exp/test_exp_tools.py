"""prep_experiments Phase B tooling (scripts/exp): no GPU, no attack run.

TB-1  expand(): axes x targets x seeds, the D4 id rule, `exclude`
TB-2  run keys: equal for equal resolved configs (shared across experiments), different for another target / attack,
      blind to the path roots (CENSOR_DATA_ROOT / CENSOR_OUTPUT_ROOT) and to CODE_VERSION-free fields
TB-3  select(): --filter on axis levels and target ids, --shard is a partition
TB-4  markers: done / failed / running / stale / pending
TB-5  aggregate: per-cell stats, paired Wilcoxon + win rate; refuses mixed true gradients (same GPU) and mixed code versions
TB-6  machine profiles: OWNER fields are refused where needed
TB-7  make_slurm: a short array of workers inside the QoS caps    TB-8  export -> import round trip
TB-9  queue files: order, shared keys once, machines disjoint      TB-10 the worker: GPU slots, time limit, STOP file
"""
from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "exp"))
import aggregate  # noqa: E402
import common  # noqa: E402

DEF = {"id": "T", "targets": {"first": 10, "increment": 10, "n": 3}, "seeds": [0, 1], "fixed": ["model=fedcola_d6"],
       "axes": {"attack": {"ig": ["attack=ig"], "gifd": ["attack=gifd"]}, "dataset": {"coco": ["targets=coco_mm"],
                                                                                      "cifar": ["targets=cifar100_mm"]}},
       "exclude": [{"attack": "ig", "dataset": "cifar"}]}


def test_tb1_expand():
    jobs = common.expand(DEF)
    assert len(jobs) == 3 * 3 * 2                                    # 3 cells (one excluded) x 3 targets x 2 seeds
    assert sorted({j["target_id"] for j in jobs}) == [10, 20, 30]
    assert not any(j["cell"] == {"attack": "ig", "dataset": "cifar"} for j in jobs)
    j = jobs[0]
    assert j["overrides"][:2] == ["model=fedcola_d6", "attack=ig"]
    assert "targets.flat.target_id=10" in j["overrides"] and "attack.flat.set_seed=0" in j["overrides"]
    assert common.target_ids({"ids": [5, 7]}) == [5, 7]


IG = ["model=fedcola_d6", "targets=coco_mm", "attack=ig", "attack.budget.img_max_iterations=100",
      "attack.budget.txt_max_iterations=100", "targets.flat.num_exp=1"]


def _key(ov):
    return common.run_key(*common.resolve(ov))


def test_tb2_run_keys(monkeypatch):
    k = _key(IG + ["targets.flat.target_id=10"])
    assert k == _key(IG + ["targets.flat.target_id=10"])                       # deterministic
    assert k == _key(list(reversed(IG)) + ["targets.flat.target_id=10"])       # override order is irrelevant
    assert k != _key(IG + ["targets.flat.target_id=20"])                       # another target
    assert k != _key(IG + ["targets.flat.target_id=10", "attack.flat.set_seed=1"])
    monkeypatch.setenv("CENSOR_DATA_ROOT", "/somewhere/else/")
    monkeypatch.setenv("CENSOR_OUTPUT_ROOT", "/other/out")
    assert k == _key(IG + ["targets.flat.target_id=10"])                       # paths are not part of the key
    monkeypatch.setattr("src.version.CODE_VERSION", "other")
    assert k != _key(IG + ["targets.flat.target_id=10"])                       # a code version bump re-keys


def test_tb3_select():
    rows = [{"run_key": f"k{i}", "cell": {"attack": a}, "target_id": t, "seed": 0}
            for i, (a, t) in enumerate([("ig", 10), ("ig", 20), ("gifd", 10), ("gifd", 20), ("gifd", 20)])]
    rows[4]["run_key"] = "k3"                                                  # duplicate key -> one job
    assert [r["run_key"] for r in common.select(rows, ["attack=gifd"], None)] == ["k2", "k3"]
    assert [r["run_key"] for r in common.select(rows, ["target_id=10"], None)] == ["k0", "k2"]
    assert [r["run_key"] for r in common.select(rows, ["attack=ig,gifd", "target_id=10"], None)] == ["k0", "k2"]
    parts = [common.select(rows, None, f"{i}/2") for i in range(2)]
    assert sorted(r["run_key"] for p in parts for r in p) == ["k0", "k1", "k2", "k3"]


def test_tb4_markers(tmp_path):
    assert common.state(tmp_path, 24) == "pending"
    common.write_marker(tmp_path, "RUNNING")
    assert common.state(tmp_path, 24) == "running"
    old = json.loads((tmp_path / "RUNNING").read_text()); old["started_epoch"] = time.time() - 25 * 3600
    (tmp_path / "RUNNING").write_text(json.dumps(old))
    assert common.state(tmp_path, 24) == "stale"
    common.write_marker(tmp_path, "FAILED")
    assert common.state(tmp_path, 24) == "failed"
    common.write_marker(tmp_path, "DONE")
    assert common.state(tmp_path, 24) == "done"


def test_tb4_dead_runner_is_stale(tmp_path, monkeypatch):
    common.write_marker(tmp_path, "RUNNING", pid=os.getpid(), proc="python")       # alive: this process
    assert common.state(tmp_path, 24) == "running"
    common.write_marker(tmp_path, "RUNNING", pid=os.getpid())                      # pid reused by something else
    assert common.state(tmp_path, 24) == "stale"
    p = subprocess.Popen(["true"]); p.wait()
    common.write_marker(tmp_path, "RUNNING", pid=p.pid)
    assert common.state(tmp_path, 24) == "stale"
    monkeypatch.setattr(common.socket, "gethostname", lambda: "node1")             # written on a compute node ...
    common.write_marker(tmp_path, "RUNNING", pid=p.pid, slurm_job="77")
    monkeypatch.setattr(common.socket, "gethostname", lambda: "login")             # ... read on the login node
    for rc, out, err, want in ((0, "77\n", "", "running"), (0, "", "", "stale"),
                               (1, "", "slurm_load_jobs error: Invalid job id specified", "stale"),
                               (1, "", "Unable to contact slurm controller", "running")):
        common._slurm_job_gone.cache_clear()
        monkeypatch.setattr(common.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, rc, out, err))
        assert common.state(tmp_path, 24) == want, err or out
    common._slurm_job_gone.cache_clear()


def test_tb4_dirty_ignores_results(tmp_path, monkeypatch):
    """Syncing results while a worker runs must not stop it; a changed code file must."""
    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@localhost", *a], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "results").mkdir(); (tmp_path / "results" / "registry.csv").write_text("a\n"); (tmp_path / "x.py").write_text("1\n")
    git("init"); git("add", "-A"); git("commit", "-m", "c")
    monkeypatch.setattr(common, "REPO", tmp_path)
    (tmp_path / "results" / "registry.csv").write_text("b\n")
    assert not common.git_state()["dirty"]
    (tmp_path / "x.py").write_text("2\n")
    assert common.git_state()["dirty"]


def test_tb4_claim(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    code = ("import sys; sys.path.insert(0, 'scripts/exp'); import common; from pathlib import Path; "
            f"print(common.claim(Path({str(tmp_path)!r}), 24))")
    with ThreadPoolExecutor(6) as ex:
        got = list(ex.map(lambda _: subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                                   cwd=common.REPO).stdout.strip(), range(6)))
    assert sorted(got) == ["False"] * 5 + ["True"]                                 # exactly one of six workers
    old = json.loads((tmp_path / "RUNNING").read_text()); old["started_epoch"] = 0
    (tmp_path / "RUNNING").write_text(json.dumps(old))
    assert common.claim(tmp_path, 24, pid=1) and common.state(tmp_path, 1e9) in ("running", "stale")


def test_tb9_queue(tmp_path, monkeypatch):
    man = {"A": [("k0", "ig", 10), ("k1", "gifd", 10)], "B": [("k1", "gifd", 10), ("k2", "cxgia", 10)]}
    monkeypatch.setattr(common, "read_manifest", lambda x: [{"run_key": k, "cell": {"attack": a}, "target_id": t, "seed": 0}
                                                            for k, a, t in man[x]])
    monkeypatch.setattr(common, "QUEUES", tmp_path)
    (tmp_path / "m.queue").write_text("# comment\nB attack=gifd,cxgia   # first\n\nA\n")
    assert [r["run_key"] for r in common.select_jobs(None, "m")] == ["k1", "k2", "k0"]     # file order, shared key once
    (tmp_path / "m.queue").write_text("A attack=typo\n")
    with pytest.raises(ValueError, match="selects no job"):
        common.select_jobs(None, "m")


def test_tb9_committed_queues():
    """The machines' queues name real cells, and no job is on two machines (`<machine>[_pN].queue`: the phases of one
    machine may share keys, e.g. X10 no_clip = an X13 gifd run; that machine runs it once)."""
    keys = {q.stem: {r["run_key"] for r in common.select_jobs(None, q.stem)} for q in common.QUEUES.glob("*.queue")}
    assert all(keys.values())
    machines: dict[str, set] = collections.defaultdict(set)
    for name, ks in keys.items():
        machines[name.split("_")[0]] |= ks
    names = sorted(machines)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            assert not machines[x] & machines[y], (x, y)


def _worker(tmp_path, monkeypatch, gpus, n, *extra, env=None):
    """run_local with a fake run_one that records its GPU and how many jobs were side by side."""
    import run_local
    prof = {"name": "m", "output_root": str(tmp_path), "max_wall_hours": 24, "gpus": gpus, "jobs_per_gpu": 2, "omp_threads": 2}
    monkeypatch.setattr(common, "machine", lambda name, need=(): prof)
    monkeypatch.setattr(common, "git_state", lambda: {"dirty": False})
    monkeypatch.setattr(common, "read_manifest", lambda x: [{"run_key": f"k{i}", "xid": "S0", "cell": {}, "target_id": 10,
                                                             "seed": 0} for i in range(n)])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    calls, live, lock = [], collections.Counter(), threading.Lock()

    def fake(cmd, cwd=None, env=None):
        g, key = env["CUDA_VISIBLE_DEVICES"], cmd[cmd.index("--key") + 1]
        with lock:
            live[g] += 1; calls.append((key, g, live[g], env["OMP_NUM_THREADS"]))
        time.sleep(0.02)
        d = tmp_path / "runs" / key; d.mkdir(parents=True); common.write_marker(d, "DONE", wall_seconds=3600)
        with lock:
            live[g] -= 1
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(run_local.subprocess, "run", fake)
    monkeypatch.setattr(sys, "argv", ["run_local.py", "--exp", "S0", "--machine", "m", *extra])
    run_local.main()
    return calls


def test_tb10_worker_spreads_over_gpus(tmp_path, monkeypatch):
    calls = _worker(tmp_path, monkeypatch, 4, 24)
    assert sorted(c[0] for c in calls) == sorted(f"k{i}" for i in range(24))       # every job once
    assert {c[1] for c in calls} == {"0", "1", "2", "3"} and max(c[2] for c in calls) == 2 and calls[0][3] == "2"


def test_tb10_worker_keeps_slurm_gpu_and_limits(tmp_path, monkeypatch, capsys):
    calls = _worker(tmp_path, monkeypatch, 1, 5, env={"CUDA_VISIBLE_DEVICES": "3"})
    assert {c[1] for c in calls} == {"3"}
    (tmp_path / "b").mkdir()
    assert _worker(tmp_path / "b", monkeypatch, 1, 5, "--time-limit", "1", "--job-hours", "2") == []
    assert "5 still to run; stopped early" in capsys.readouterr().out
    (tmp_path / "b" / "STOP").touch()
    assert _worker(tmp_path / "b", monkeypatch, 1, 5) == []


def test_tb10_ctrl_c_starts_nothing_new(tmp_path):
    """A real SIGINT to the process group, as in a terminal: the running job dies, no other one starts."""
    import signal
    code = f"""
import subprocess, sys, pathlib
sys.path.insert(0, "scripts/exp"); import common, run_local
common.machine = lambda n, need=(): dict(name="m", output_root={str(tmp_path)!r}, max_wall_hours=24)
common.git_state = lambda: dict(dirty=False)
common.read_manifest = lambda x: [dict(run_key=f"k{{i}}", xid="S0", cell={{}}, target_id=1, seed=0) for i in range(5)]
real = subprocess.run
def fake(cmd, **kw):
    print("START", flush=True); return real(["sleep", "30"])
run_local.subprocess.run = fake
sys.argv = ["run_local.py", "--exp", "S0", "--machine", "m"]; run_local.main()
"""
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, cwd=common.REPO, start_new_session=True)
    while "START" not in p.stdout.readline():
        pass
    time.sleep(1)                                                          # the job itself is running by now
    os.killpg(p.pid, signal.SIGINT)
    out = p.communicate(timeout=20)[0]
    assert "START" not in out and "stopped early: Ctrl-C" in out


def _frame(n=8, mixed_sha=False, mixed_code=False):
    rng = np.random.default_rng(0)
    rows = []
    for t in range(n):
        base = rng.uniform(0.5, 0.8)
        for lv, shift in (("gifd", 0.0), ("cxgia", -0.05)):
            rows.append({"run_key": f"{lv}{t}", "attack": lv, "dataset": "coco", "target_id": 10 * (t + 1), "seed": 0,
                         "lpips_vgg": base + shift, "lpips_alex": base, "psnr": 10 - shift, "ssim": 0.1,
                         "text_bleu": 1.0, "text_rouge1": 1.0, "gpu": "A40",
                         "code_version": "v2" if (mixed_code and lv == "cxgia" and t == 0) else "v1",
                         "tg_sha256": "x" if (mixed_sha and lv == "cxgia" and t == 0) else f"sha{t}", "tg_norm": 1.0 + t})
    return pd.DataFrame(rows)


D = {"axes": {"attack": {}, "dataset": {}}, "compare": [{"axis": "attack", "level": "cxgia", "reference": "gifd"}]}


def test_tb5_aggregate():
    df = _frame()
    c = aggregate.cells(D, df)
    assert set(c["attack"]) == {"gifd", "cxgia"} and (c["n"] == 8).all()
    cx = c[c["attack"] == "cxgia"].iloc[0]; gf = c[c["attack"] == "gifd"].iloc[0]
    assert abs((gf["lpips_vgg_mean"] - cx["lpips_vgg_mean"]) - 0.05) < 1e-9
    assert cx["lpips_vgg_ci_lo"] <= cx["lpips_vgg_mean"] <= cx["lpips_vgg_ci_hi"]
    k = aggregate.compare(D, df)
    r = k.iloc[0]
    assert r["n_pairs"] == 8 and r["lpips_vgg_win"] == 1.0 and r["lpips_vgg_p"] < 0.01
    assert abs(r["lpips_vgg_diff"] + 0.05) < 1e-9
    with pytest.raises(SystemExit, match="sha256"):
        aggregate.compare(D, _frame(mixed_sha=True))
    with pytest.raises(SystemExit, match="code versions"):
        aggregate.cells(D, _frame(mixed_code=True))
    assert k["same_gradient"].tolist() == [True]


def test_tb5b_aggregate_same_gradient_false():
    """B55: an axis that changes the true gradient by design (R0 model, X11 pairing) opts out of V4 for that entry only."""
    d = {"axes": D["axes"], "compare": [{**D["compare"][0], "same_gradient": False}]}
    k = aggregate.compare(d, _frame(mixed_sha=True))                       # no refusal
    r = k.iloc[0]
    assert r["n_pairs"] == 8 and r["same_gradient"] == False and r["lpips_vgg_win"] == 1.0   # noqa: E712
    both = {"axes": D["axes"], "compare": d["compare"] + D["compare"]}    # the default entry is still checked
    with pytest.raises(SystemExit, match="sha256"):
        aggregate.compare(both, _frame(mixed_sha=True))
    with pytest.raises(SystemExit, match="same_gradient"):
        aggregate.compare({"axes": D["axes"], "compare": [{**D["compare"][0], "same_gradient": "no"}]}, _frame())


def test_tb6_machine_profiles():
    assert common.machine("laptop", need=("output_root",))["scheduler"] == "none"
    with pytest.raises(ValueError, match="data_root"):
        common.machine("aws_g4", need=("data_root",))
    with pytest.raises(KeyError):
        common.machine("nope")


def _slurm_prof(**kw):
    prof = {"name": "cl", "scheduler": "slurm", "partition": "cybersecurity", "qos": "low_gpu", "qos_long": "lng_job",
            "max_concurrent_gpus": 1, "max_wall_hours": 24, "time": "23:30:00", "gres": "gpu:1", "cpus_per_task": 8,
            "mem_gb": 32, "jobs_per_gpu": 2, "env_name": "censor", "conda": "~/miniconda3/bin/conda", "repo": "~/censor",
            "data_root": "~/d/", "output_root": "~/o", "assets": "~/a", "paths_preset": "cluster", "nodelist": "",
            "qos_caps": {"low_gpu": {"cpus": 8, "gpus": 1, "mem_gb": 32, "max_jobs": 10, "hours": 24},
                         "lng_job": {"cpus": 24, "gpus": 1, "mem_gb": 64, "max_jobs": 1, "hours": 48}}}
    prof.update(kw)
    return prof


def _make_slurm(tmp_path, monkeypatch, prof, *extra, name="S0_cl"):
    import make_slurm
    prof = {**prof, "output_root": str(tmp_path / "o")}
    monkeypatch.setattr(common, "machine", lambda name, need=(): prof)
    monkeypatch.setattr(common, "read_manifest", lambda x: [{"run_key": f"k{i}", "cell": {}, "target_id": 10, "seed": 0}
                                                            for i in range(5)])
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(sys, "argv", ["make_slurm.py", "--exp", "S0", "--machine", "cl", *extra])
    make_slurm.main()
    return (tmp_path / "slurm" / f"{name}.sbatch").read_text()


def test_tb7_make_slurm_within_qos_caps(tmp_path, monkeypatch):
    s = _make_slurm(tmp_path, monkeypatch, _slurm_prof())
    assert "#SBATCH --partition=cybersecurity" in s and "#SBATCH --qos=low_gpu" in s
    assert "#SBATCH --array=0-7%1" in s                              # workers, one GPU at a time
    assert "#SBATCH --cpus-per-task=8" in s and "#SBATCH --mem=32G" in s and "#SBATCH --time=23:30:00" in s
    assert "#SBATCH --chdir=/tmp" in s and "#SBATCH --output=/tmp/censor_S0_cl_%A_%a.out" in s
    assert not any("~" in l for l in s.splitlines() if l.startswith("#SBATCH"))          # Slurm does not expand ~
    assert "LOG=slurm/logs/S0_cl_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_$SLURM_ARRAY_TASK_ID.out" in s
    assert "${LOG%.out}.gpu.csv" in s and "srun" not in s
    assert "--exp S0 --parallel 2 --time-limit 23.25 --job-hours 4.00" in s and "source scripts/setup/env.sh" in s
    assert "--nodelist" not in s
    s = _make_slurm(tmp_path, monkeypatch, _slurm_prof(nodelist="cyberserver1"), "--long")
    assert "#SBATCH --qos=lng_job" in s and "#SBATCH --time=47:30:00" in s and "#SBATCH --nodelist=cyberserver1" in s
    assert "#SBATCH --array=0-0%1" in s                              # lng_job: 1 job per user
    caps = {**_slurm_prof()["qos_caps"], "hig_gpu": {"cpus": 16, "gpus": 2, "mem_gb": 64, "max_jobs": 2, "hours": 24}}
    s = _make_slurm(tmp_path, monkeypatch, _slurm_prof(qos_caps=caps), "--qos", "hig_gpu")
    assert "#SBATCH --array=0-1%2" in s                              # two GPUs at once
    s = _make_slurm(tmp_path, monkeypatch, _slurm_prof(), "--tasks", "1", "--time", "01:00:00", "--name", "t", name="t")
    assert "#SBATCH --array=0-0%1" in s and "--time-limit 0.75 --job-hours 0.25" in s


def test_tb7_make_slurm_nothing_pending(tmp_path, monkeypatch):
    for i in range(5):
        d = tmp_path / "o" / "runs" / f"k{i}"; d.mkdir(parents=True); common.write_marker(d, "DONE")
    with pytest.raises(SystemExit, match="nothing pending"):
        _make_slurm(tmp_path, monkeypatch, _slurm_prof())


def test_tb7_make_slurm_refuses_above_caps(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="exceeds the low_gpu caps"):
        _make_slurm(tmp_path, monkeypatch, _slurm_prof(mem_gb=64))
    with pytest.raises(SystemExit, match="not in the cl qos_caps"):
        _make_slurm(tmp_path, monkeypatch, _slurm_prof(), "--qos", "job_array")


def _fake_run(runs: Path, key: str, state: str, lpips: float):
    d = runs / key
    (d / "export").mkdir(parents=True, exist_ok=True)
    common.write_marker(d, state)
    (d / "job.json").write_text("{}")
    (d / "export" / "result.json").write_text(json.dumps({"lpips": lpips}))
    (d / "out").mkdir(exist_ok=True); (d / "out" / "big.bin").write_bytes(b"x" * 100)   # must NOT be exported


def test_tb8_export_import_roundtrip(tmp_path, monkeypatch):
    import export_results, import_results
    runs = tmp_path / "cluster" / "runs"
    k1, k2, k3 = "a" * 16, "b" * 16, "c" * 16
    _fake_run(runs, k1, "DONE", 0.5); _fake_run(runs, k2, "RUNNING", 0.0); _fake_run(runs, k3, "FAILED", 0.0)
    monkeypatch.setattr(common, "machine", lambda name, need=(): {"name": "cl", "output_root": str(tmp_path / "cluster")})
    monkeypatch.setattr(common, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(sys, "argv", ["x", "--machine", "cl", "--out", str(tmp_path / "exp")])
    export_results.main()
    arch = next((tmp_path / "exp").glob("cl_*.tar.gz"))
    import tarfile
    names = tarfile.open(arch).getnames()
    assert f"cl/runs/{k1}/export/result.json" in names and not any("out/" in n for n in names)
    # local copy of k2 is already DONE: an archive saying RUNNING must not downgrade it
    _fake_run(tmp_path / "results" / "runs" / "cl", k2, "DONE", 0.7)
    monkeypatch.setattr(sys, "argv", ["x", str(arch), "--no-collect"])
    import_results.main()
    dest = tmp_path / "results" / "runs" / "cl"
    assert common.state(dest / k1, 24) == "done" and common.state(dest / k3, 24) == "failed"
    assert common.state(dest / k2, 24) == "done"
    assert json.loads((dest / k2 / "export" / "result.json").read_text())["lpips"] == 0.7
    import_results.main()                                                   # same archive again: no change
    assert common.state(dest / k1, 24) == "done"


def test_tb8_import_refuses_unexpected_paths(tmp_path, monkeypatch):
    import import_results, tarfile, io
    arch = tmp_path / "bad.tar.gz"
    with tarfile.open(arch, "w:gz") as t:
        data = b"x"; info = tarfile.TarInfo("cl/../../etc/passwd"); info.size = 1; t.addfile(info, io.BytesIO(data))
    monkeypatch.setattr(common, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(sys, "argv", ["x", str(arch), "--no-collect"])
    with pytest.raises(SystemExit, match="REFUSED"):
        import_results.main()
    assert not (tmp_path / "results").exists()


def test_tb8_import_folder_oldest_first(tmp_path, monkeypatch):
    """A folder of archives (fetch_results.ps1 output) is imported in name order: the later export wins."""
    import export_results, import_results
    runs = tmp_path / "m" / "runs"
    k = "d" * 16
    monkeypatch.setattr(common, "machine", lambda name, need=(): {"name": "m", "output_root": str(tmp_path / "m")})
    monkeypatch.setattr(common, "RESULTS", tmp_path / "results")
    folder = tmp_path / "fetched"
    for stamp, state, lp in (("0900", "RUNNING", 0.0), ("1000", "DONE", 0.4)):
        _fake_run(runs, k, state, lp)
        monkeypatch.setattr(export_results.time, "strftime", lambda fmt, s=stamp: f"20261216-{s}")
        monkeypatch.setattr(sys, "argv", ["x", "--machine", "m", "--out", str(folder)])
        export_results.main()
        for mk in ("DONE", "FAILED", "RUNNING"):
            (runs / k / mk).unlink(missing_ok=True)
    assert sorted(p.name for p in folder.glob("*.tar.gz")) == ["m_20261216-0900.tar.gz", "m_20261216-1000.tar.gz"]
    monkeypatch.setattr(sys, "argv", ["x", str(folder), "--no-collect"])
    import_results.main()
    dest = tmp_path / "results" / "runs" / "m" / k
    assert common.state(dest, 24) == "done"
    assert json.loads((dest / "export" / "result.json").read_text())["lpips"] == 0.4
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "empty_or_missing"), "--no-collect"])
    with pytest.raises(SystemExit, match="not found"):
        import_results.main()
