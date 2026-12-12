"""Load every Core ML file of a Cohere v2 model folder one at a time, cold (empty Neural Engine cache) then warm, and
report seconds and memory per file: this process's footprint and the peak resident size of the Mac's
ANECompilerService while the file compiles (on the Mac the Neural Engine compile runs there, not in the app).

load_probe.py <model folder> [--units ane|gpu|cpu|all] [--heads-units cpu] [--decoder-units ane] [--cache-name N]

Run it through a copy of the interpreter with its own name (--cache-name is the folder under ~/Library/Caches that
Core ML keys its compile cache on); `cold` clears that folder first. The phone's numbers differ: there the compile
runs in the app and the Neural Engine memory is charged to it (see the iOS harness).
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time

import coremltools as ct

UNITS = {"gpu": ct.ComputeUnit.CPU_AND_GPU, "ane": ct.ComputeUnit.CPU_AND_NE, "cpu": ct.ComputeUnit.CPU_ONLY,
         "all": ct.ComputeUnit.ALL}


def compiler_rss_mb():
    out = subprocess.run(["ps", "-axo", "rss=,comm="], capture_output=True, text=True).stdout
    return sum(int(line.split()[0]) for line in out.splitlines() if "ANECompilerService" in line) / 1024


def footprint_mb():
    out = subprocess.run(["footprint", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "phys_footprint:" in line:
            value, unit = line.split("phys_footprint:")[1].split()[:2]
            return float(value) * {"KB": 1 / 1024, "MB": 1, "GB": 1024}[unit]
    return 0.0


def load(path, units):
    baseline = compiler_rss_mb()
    peak = [baseline]
    done = threading.Event()

    def sample():
        while not done.is_set():
            peak[0] = max(peak[0], compiler_rss_mb())
            time.sleep(0.05)

    sampler = threading.Thread(target=sample)
    sampler.start()
    start = time.perf_counter()
    model = ct.models.CompiledMLModel(str(path), compute_units=units)
    seconds = time.perf_counter() - start
    done.set()
    sampler.join()
    return model, seconds, peak[0] - baseline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--units", default="ane", choices=UNITS)
    parser.add_argument("--heads-units", default="cpu", choices=UNITS)
    parser.add_argument("--decoder-units", default="ane", choices=UNITS)
    parser.add_argument("--cache-name", default=pathlib.Path(sys.executable).name)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    folder = pathlib.Path(args.folder)
    files = json.loads((folder / "cohere_v2.json").read_text())["files"]
    encoder = [p["file"] for p in files["encoder_pieces"]] if "encoder_pieces" in files else [files["encoder"]["file"]]
    plan = [(f, args.units) for f in encoder] + [(files["timing_heads"]["file"], args.heads_units),
                                                 (files["cross_kv"]["file"], args.decoder_units),
                                                 (files["decoder_step"]["file"], args.decoder_units)]
    cache = pathlib.Path.home() / "Library" / "Caches" / args.cache_name
    report = {}
    for phase in ("cold", "warm"):
        if phase == "cold":
            shutil.rmtree(cache, ignore_errors=True)
        rows = []
        held = []
        for name, units in plan:
            model, seconds, compiler_peak = load(folder / name, UNITS[units])
            held.append(model)
            rows.append({"file": name, "units": units, "seconds": round(seconds, 2),
                         "compiler_growth_mb": round(compiler_peak), "footprint_mb": round(footprint_mb())})
            print(f"{phase} {name} {units}: {seconds:.2f} s, ANECompilerService +{compiler_peak:.0f} MB, "
                  f"footprint {rows[-1]['footprint_mb']} MB", flush=True)
        report[phase] = rows
        del held
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
