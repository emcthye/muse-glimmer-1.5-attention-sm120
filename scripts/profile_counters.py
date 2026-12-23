"""Counters of the kept steps from their Nsight Compute reports: one JSON line per kernel launch. Reads the reports, changes nothing.
usage: CUDA_HOME=... scripts/profile_counters.py <folder with the .ncu-rep files> > results/profiles/counters.jsonl"""
import csv, io, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
M = {"time_us": "gpu__time_duration.sum", "blocks": "launch__grid_size", "threads_per_block": "launch__block_size", "registers": "launch__registers_per_thread",
     "tensor_core_busy_pct": "sm__inst_executed_pipe_tensor_subpipe_hmma.avg.pct_of_peak_sustained_elapsed", "sm_cycles_active_avg": "sm__cycles_active.avg", "cycles": "gpc__cycles_elapsed.max",
     "instructions": "smsp__inst_executed.sum", "stack_requests": "derived__local_spilling_requests", "dram_read_bytes": "dram__bytes_op_read.sum", "l2_hit_pct": "lts__t_sector_hit_rate.pct"}
SCALE = {"Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "ns": 1e-3, "nsecond": 1e-3, "ms": 1e3, "msecond": 1e3}


def read(rep):
    raw = subprocess.run([str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin/ncu"), "-i", str(rep), "--csv", "--page", "raw"], capture_output=True, text=True, check=True).stdout
    rows = list(csv.reader(io.StringIO(raw))); head, unit = rows[0], rows[1]; ix = {k: i for i, k in enumerate(head)}; out = []
    side, name = re.match(r"(dec|pre)-(\w+?)-L", rep.name).groups()
    for n, r in enumerate(rows[2:]):
        d = {"kernel": f"{side}-{name}", "launch": n + 1}
        for k, m in M.items():
            i = ix.get(m)
            if i is not None and r[i] not in ("", "n/a"):
                d[k] = round(float(r[i].replace(",", "")) * SCALE.get(unit[i].split("/")[0], 1), 3)
        out.append(d)
    return out


reps = sorted(p for p in Path(sys.argv[1]).glob("*.ncu-rep") if re.match(r"(dec|pre)-", p.name))
with ThreadPoolExecutor(8) as ex:
    for rows in ex.map(read, reps):
        for d in rows:
            print(json.dumps(d))
