# The page of the benchmark

`index.html` runs FlexFlowSim in the visitor's browser. Python is loaded through
[Pyodide](https://pyodide.org) (CPython compiled to WebAssembly), and the page executes
the simulator files of this repository unchanged. A run uses the random seeds of the
reference results, so a rule run with 10 replications gives the value stored in
`benchmark_reference.csv` exactly.

| File | What it is |
|---|---|
| `index.html`, `app.js` | the page |
| `worker.js` | loads Python and runs the simulator off the main thread |
| `ffs_web.py` | the Python side: chooses what to run and packs the numbers; it computes no result itself |
| `build.py` | writes the two files below from the repository |
| `sources.json` | the simulator files the page runs, copied unchanged |
| `data.js` | instances, reference results, parameters of the searched rules, one example run |

After a change to the simulator, the configurations, the reference results or `ffs_web.py`:

    python docs/build.py            # write sources.json and data.js again
    python docs/build.py --check    # what the automatic tests run

The page is served by GitHub Pages from this folder (Settings, Pages, branch
`simulation-revision`, folder `/docs`). To try it on a computer, serve the repository
with `python -m http.server` and open `docs/index.html`.

Learned policies are shown as stored results. They cannot be run in the page, because the
library that executes them is not available in the browser.
