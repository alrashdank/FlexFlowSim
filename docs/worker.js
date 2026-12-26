// Runs the simulator off the main thread, so that the page stays responsive.
// Python comes from Pyodide (CPython compiled to WebAssembly). The simulator
// files are those of the repository, copied into sources.json by build.py.

let py = null;
let web = null;

const post = (message) => self.postMessage(message);

self.onmessage = async (event) => {
  const m = event.data;
  try {
    if (m.type === "init") await init(m.config);
    else if (m.type === "run") run(m);
  } catch (error) {
    post({ type: "error", id: m.id, message: lastLine(error) });
  }
};

// A Python error arrives as a whole traceback; the last line says what went wrong.
function lastLine(error) {
  const text = String((error && error.message) || error).trim();
  const lines = text.split("\n").filter((l) => l.trim());
  return lines.length ? lines[lines.length - 1].trim() : "Unknown error";
}

async function init(config) {
  post({ type: "status", step: 1, text: "Loading Python" });
  const { loadPyodide } = await import(config.pyodide + "pyodide.mjs");
  py = await loadPyodide({ indexURL: config.pyodide });

  post({ type: "status", step: 2, text: "Loading NumPy, SimPy and Gymnasium" });
  await py.loadPackage(config.packages, { messageCallback: () => {} });

  post({ type: "status", step: 3, text: "Loading the simulator" });
  const response = await fetch(config.sources);
  if (!response.ok) throw new Error("The simulator files could not be loaded (" + response.status + ")");
  const { files } = await response.json();
  for (const [path, text] of Object.entries(files)) {
    const full = "/ffs/" + path;
    py.FS.mkdirTree(full.slice(0, full.lastIndexOf("/")));
    py.FS.writeFile(full, text);
  }
  py.runPython('import sys\nsys.path[:0] = ["/ffs", "/ffs/revision_experiments"]');
  web = py.pyimport("ffs_web");
  post({ type: "ready", versions: JSON.parse(web.versions()), pyodide: py.version });
}

function run(m) {
  if (!web) throw new Error("Python is still loading");
  const progress = (text) => post({ type: "progress", id: m.id, ...JSON.parse(text) });
  const out = web.run(m.cell, m.spec, m.information, m.reps, m.frames, progress);
  post({ type: "result", id: m.id, result: JSON.parse(out) });
}
