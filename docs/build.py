"""
Builds the two data files of the page docs/index.html.

    python docs/build.py            # write docs/sources.json and docs/data.js
    python docs/build.py --check    # exit with an error if they are out of date

sources.json  the simulator files that the page runs in the browser, copied
              unchanged from this repository (listed in SOURCES below)
data.js       what the page shows before anything is computed: the instances,
              the reference results (benchmark_reference.csv), the parameters
              of the three searched rules, and one example run

The page computes nothing from these files except the picture. A run started
in the page executes the copied files with the seeds of the reference
results, so its numbers can be compared with benchmark_reference.csv.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REV = os.path.join(ROOT, "revision_experiments")
sys.path[:0] = [ROOT, REV, HERE]

SOURCES = ["env.py", "baselines.py",
           "revision_experiments/measure.py", "revision_experiments/policy_spec.py",
           "revision_experiments/steady_train.py", "revision_experiments/steady_state_eval.py",
           "revision_experiments/gp_rules.py", "revision_experiments/noisy_sed.py"]
EXAMPLE = dict(cell="electronics_2x3x2_load085", spec="ShortestExpectedDelay", information="committed",
               reps=10, frames=400)
KINDS = {"rule": "rule", "searched rule": "searched", "learned": "learned", "published baseline": "earlier",
         "reference: machine chosen at each stage (not a policy of the benchmark)": "reference"}
LEVELS = {"queue": "steady_out", "committed": "steady_out_committed"}


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read()


def sources(cells):
    files = {p: read(p) for p in SOURCES}
    files["ffs_web.py"] = read("docs/ffs_web.py")
    for c in cells:
        files[f"configs/grid/{c}.json"] = read(f"configs/grid/{c}.json")
    return {"note": "Copied unchanged from the repository by docs/build.py. Do not edit.", "files": files}


def num(text, digits):
    return round(float(text), digits) if text not in ("", None) else None


def reference():
    rows = []
    with open(os.path.join(ROOT, "benchmark_reference.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if "[" in r["policy"]:                      # variants of the training runs: not shown in the page
                continue
            rows.append([r["cell"], r["information"], r["policy"], KINDS[r["kind"]], r["runs"],
                         r["stable"] == "True", num(r["largest_machine_load"], 3), num(r["total_cost_rate"], 3),
                         num(r["total_cost_rate_hw"], 3), num(r["lead_time"], 2), num(r["completion_fraction"], 4)])
    return rows


def searched(cells):
    """Parameters found by the three searches, per instance and information level."""
    out = {}
    for c in cells:
        out[c] = {}
        for level, folder in LEVELS.items():
            d = {}
            p = os.path.join(REV, folder, f"noisy_{c}.json")
            if os.path.exists(p):
                d["NoisyExpectedDelay"] = "noisy:" + repr(float(json.load(open(p))["theta"]))
            p = os.path.join(REV, folder, f"tuning_{c}.json")
            if os.path.exists(p):
                w = json.load(open(p))["weights_service_cost"]
                d["TunedComposite"] = f"composite:{w[0]!r},{w[1]!r}"
            p = os.path.join(REV, folder, f"gp_{c}.json")
            if os.path.exists(p):
                d["GeneticProgramming"] = "expr:" + json.load(open(p))["chosen"]["expression"]
            out[c][level] = d
    return out


def build():
    import ffs_web as W
    cells = json.loads(W.cells())
    names = [c["cell"] for c in cells]
    example = json.loads(W.run(EXAMPLE["cell"], EXAMPLE["spec"], EXAMPLE["information"], EXAMPLE["reps"], EXAMPLE["frames"]))
    example.pop("seconds")                              # the only field that differs from run to run
    data = {"cells": cells, "reference": reference(), "searched": searched(names), "example": example}
    src = json.dumps(sources(names), indent=0, ensure_ascii=False, sort_keys=True) + "\n"
    js = ("// Written by docs/build.py from the files of the repository. Do not edit.\n"
          "export const DATA = " + json.dumps(data, separators=(",", ":"), ensure_ascii=False, sort_keys=True) + ";\n")
    return {"sources.json": src, "data.js": js}


def same(a, b):
    """Equal, with numbers compared to nine digits: the example run is
    computed again on the machine that checks, and the last digit of a sum
    may depend on the version of a library."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    return a == b


def parsed(name, text):
    return json.loads(text if name.endswith(".json") else text[text.index("{"):text.rindex("}") + 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the files in docs/ and change nothing")
    a = ap.parse_args()
    stale = []
    for name, text in build().items():
        path = os.path.join(HERE, name)
        if a.check:
            if not os.path.exists(path) or not same(parsed(name, open(path, encoding="utf-8").read()), parsed(name, text)):
                stale.append(name)
        else:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            print(f"docs/{name}: {len(text) / 1e3:.0f} kB")
    if stale:
        sys.exit("out of date: " + ", ".join("docs/" + s for s in stale) + ". Run: python docs/build.py")
    if a.check:
        print("docs/sources.json and docs/data.js are up to date")


if __name__ == "__main__":
    main()
