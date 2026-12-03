# MAMMA GUI

<p align="center">
  <img src="frontend/src/assets/dde8493fc3c936ece0e21797e939c09c940edb80.png" alt="MAMMA logo" width="600" />
</p>

A browser UI for the MAMMA multi-view body-fitting pipeline: define
captures, submit runs, follow them step by step, browse the results and
export them. A run executes on this machine or, over SSH, on an HTCondor
cluster. Execution is the same `inference` runner the CLI uses
(`python -m inference run …`); this directory is orchestration, UI and
bookkeeping on top of it.

![MAMMA GUI: the Home, Captures, New task, Tasks, Results and Exporter pages, a preview video of the fitted bodies and a scene in the Rerun viewer](assets/gui_overview.jpg)

| | |
|---|---|
| **Backend** | Flask, serves a JSON API and (in prod mode) the built React bundle. |
| **Frontend** | React 18 + TypeScript + Tailwind v4, bundled with Vite. |
| **Job submission** | One `runner_main.py` process per task, a thin shim over `inference.runner.run_dag`. For a cluster run it submits the remote DAG and tracks it. |
| **DB** | SQLite, single file under `gui/var/` (gitignored). |
| **Pipeline engines** | `conda` (default), `apptainer`, or `docker`, per step; or a cluster profile for the whole run. |
| **Auth** | None, single-user local tool. Bound to `127.0.0.1` by default. |

## Install

**With the pipeline** (runs execute on this machine). The `mamma` conda env
of the parent repo already holds what the GUI needs (Flask, waitress,
Node 20). Follow [`INSTALL.md`](../docs/INSTALL.md), then:

```bash
conda activate mamma
(cd gui/frontend && npm install)    # one-time
```

**GUI only** (for example a laptop that submits to a cluster). A plain venv
from [`requirements/requirements-gui.txt`](../requirements/requirements-gui.txt)
plus Node 20; the header of that file lists what works. This environment
drives runs but cannot execute pipeline steps itself. See
[`docs/CLUSTER.md`](../docs/CLUSTER.md).

## Run

Activate the environment first (`conda activate mamma`, or the GUI-only venv).

**Dev mode**, hot module replacement, two ports, Werkzeug backend
(debugger and auto-reloader on):

```bash
gui/scripts/dev.sh
```

- Flask on http://localhost:8000
- Vite on http://localhost:3000 (proxies `/api/*` to :8000)
- Open <http://localhost:3000>.

**Prod mode**, single port, waitress, static React bundle, no Vite, no
debugger:

```bash
gui/scripts/prod.sh                  # build once, then serve
gui/scripts/prod.sh --skip-build     # reuse gui/frontend/build/ if present
```

- Flask + bundle on http://localhost:8000
- Run it without `--skip-build` after any frontend change.

Both scripts keep the GUI state (database, captures, run configs, your
presets) in `gui/var/`. `Ctrl-C` stops the servers and their child
processes.

## UI tour

Six top-level tabs:

| Tab | Purpose |
|---|---|
| **Home** | Landing page. The **Quickstart** demo wizard, sign-in for the gated downloads, the state of the pipeline assets (body models, weights) with their downloads, and the MAMMA dataset downloader. |
| **Captures** | The capture list; shipped examples carry an **example** badge. **New capture** creates one from a footage root and a calibration file. **Edit** opens a capture: sources, calibration with a camera-rig preview and the up-axis, cameras, sequences, FPS, delete. |
| **Tasks** | Submit runs and follow them. One row per (task, sequence), one status cell per step, with status filters, a "Latest runs" collapse, a Status/Timing switch and a search box. Click a cell for the side panel: status, the step's `.out` and `.err` logs, **View run config**, **Browse outputs**. Row actions stop, restart, re-sync (cluster runs) and delete. **Import previous runs** registers runs made outside the GUI, for example with the CLI. |
| **Results** | Browse the outputs of past runs. Pick a capture, then a task and a sequence: the output files of every step are listed and open in place (logs, NPZ, videos, `.rrd` scenes in the Rerun viewer), next to the preview video, a 3D viewer of the fitted bodies and an export panel. |
| **Exporter** | Export the fitted SMPL-X animation to npz, FBX, Alembic, BVH or USD, with a 3D preview. See [`docs/EXPORT.md`](../docs/EXPORT.md). |
| **Docs** | A condensed in-app copy of the main README and `docs/`. |

## Quickstart

Goal: the bundled example clip (`mamma_example`, 4 cameras) through all
five steps, about 5 to 10 minutes on a GPU.

Before you start:

- The pipeline is installed and `python -m inference doctor` reports
  **PASS** (body models, weights and the downsampled-verts pickle are in
  `data/`).
- The example clip is on disk. Home shows **Example ready**; if it does
  not, download it there (about 56 MB, no account) or run
  `bash data/download_example.sh`.

Steps:

1. `gui/scripts/dev.sh`, then open <http://localhost:3000>.
2. **Home** → Quickstart → **Run demo**. The wizard has three steps:
   - *Pick a capture*: `mamma_example` is preselected.
   - *Pick a pipeline configuration*: `quick` is preselected (frames
     60 to 120, SAM 2).
   - *Review and submit the task*: click **Submit**.
3. The GUI switches to **Tasks**. The cells of the new row go
   `Waiting → Running → Done` one step after the other (the page
   refreshes every 2 s).
4. Click a cell for its logs. Open **Results** → `mamma_example` for the
   outputs.

The outputs land in

```
output/<step>/<output_id>/mamma_example/pushing_and_lifting_from_ground/
```

where `<output_id>` is the task number unless you set one. The same run
from the CLI:

```bash
python -m inference run --cfg configs/examples/presets/quick.yaml \
    --capture configs/examples/captures/mamma_example.json --out-tag demo -v
```

## Running your own footage

**Tasks** → **New task** has three steps:

1. **Capture.** *Define new capture* (footage root, calibration file,
   camera FPS, a name) or *Pick existing*. See
   [`docs/YOUR-DATA.md`](../docs/YOUR-DATA.md) for the footage layout and
   the calibration formats.
2. **Pipeline Configuration Preset.** Pick a preset and edit it if needed:
   the engine and the frame range for the whole run, then per step the
   common settings, the **Advanced flags** (with **View available flags**,
   the step script's own `--help`) and the engine.
3. **Run details.** Sequences, cameras, output dir, output ID and which
   steps to run. **View commands** shows the exact commands without
   running them; **Run** submits.

### Presets

A preset is a reusable pipeline configuration. The shipped ones, `full`
(all frames) and `quick` (a 2 s slice), are read from
[`configs/examples/presets/`](../configs/examples/presets) and are
read-only. **Save as preset…** in the form stores your edited copy under
`gui/var/interface/samples/presets/user/`; it then appears in the same
picker.

### Cluster runs

In step 2, set the engine to **cluster (HTCondor, over SSH)** and pick or
add a cluster profile. The run is then submitted as HTCondor jobs, the
steps use the environment of the profile, and the outputs are written to
the profile's workspace on the cluster. The footage and the calibration
must be on storage the cluster can read; a submit checks this first. If
this machine mounts that storage under another path than the cluster
uses, set **Shared folders** in the profile. Setup and details:
[`docs/CLUSTER.md`](../docs/CLUSTER.md).

## Pipeline

Body branch only; the public release ships 5 steps:

```
ma_cap → ma_masks → ma_2d → ma_3d → ma_vis
```

Each step is built by `inference/steps/<step>.py` (in the parent repo).
Run order follows each step's `dependencies` list in the run config. See
[`docs/steps.md`](../docs/steps.md) for the DAG and the per-step
directories.

### Run config

A run config is YAML or JSON. Canonical example:
[`configs/examples/presets/quick.yaml`](../configs/examples/presets/quick.yaml).
Schema reference: [`docs/CONFIGS.md`](../docs/CONFIGS.md). The GUI writes
the config of every task it submits to
`gui/var/interface/run_configs/run_<task_id>.json` (**View run config** in
the side panel shows it), and the CLI accepts the same file with `--task`.

### Engines

Each step declares its engine in the run config:

| `engine` | What runs | When to pick it |
|---|---|---|
| `conda` | `conda run -n <env> python <script> ...` on the host | Default. No container needed. |
| `apptainer` | `apptainer run --nv --bind <list> <sif> <script> ...` | Machines and clusters with Apptainer. Needs `sif_path`. |
| `docker` | `docker run --rm --gpus all -v <list> <image> python <script> ...` | Machines with Docker. Needs `docker_image`. |

One image serves all steps: `mamma:v1.1.0` for Docker, `mamma.sif` for
Apptainer; see [`docker/README.md`](../docker/README.md). Engines can be
mixed per step.

## Verifying without the UI

A GUI task is a regular `inference` run. If you suspect the GUI layer, run
the same thing headless:

```bash
# Pre-flight check of the environment and the model files
python -m inference doctor

# The demo run, full DAG
python -m inference run --cfg configs/examples/presets/quick.yaml \
    --capture configs/examples/captures/mamma_example.json --out-tag standalone -v

# A task exactly as the GUI submitted it
python -m inference run --task gui/var/interface/run_configs/run_<task_id>.json --out-tag standalone -v
```

If the CLI run succeeds and the GUI run does not, the issue is in
`gui/backend/app.py` or `gui/backend/runner_main.py`, not in the pipeline.

## HTTP API

The backend exposes a JSON API under `/api/*`, consumed by the frontend. In
prod mode the React bundle is served at `/` from the same origin. The
routes are defined in `gui/backend/app.py` and in the modules listed below.

| Prefix | Purpose | Module |
|---|---|---|
| `/api/captures`, `/api/calib` | Captures: list, create, read, edit, delete, thumbnails; calibration checks and the rig preview. | `app.py` |
| `/api/tasks`, `/api/processes` | Submit, history, stop, restart, delete, re-sync, command preview. | `app.py` |
| `/api/task-presets`, `/api/steps`, `/api/settings` | Presets; per-step settings and flags; how many tasks run at once. | `app.py` |
| `/api/files`, `/api/rrd`, `/api/visualizations` | File listing and previews for the Results tab, the Rerun viewer. | `app.py` |
| `/api/sync` | Import of runs made outside the GUI. | `app.py` |
| `/api/clusters`, `/api/schedulers` | Cluster profiles: list, save, test, connection state. | `cluster_api.py` |
| `/api/data`, `/api/example`, `/api/datasets` | State and download of the pipeline assets, the example clip and the MAMMA datasets. | `data_readiness.py`, `app.py`, `dataset_downloader.py` |
| `/api/exporter` | The Exporter tab. | `exporter.py` |

## Layout

```
gui/
├── backend/      # Flask app (app.py), the modules above, SQLite layer (db.py),
│                 # runner_main.py (one process per task), tests/
├── frontend/     # React app: src/App.tsx (tabs), src/components/
├── scripts/      # dev.sh (Flask :8000 + Vite :3000), prod.sh (waitress :8000)
├── var/          # gitignored state: database, captures, run configs, your presets, caches
└── README.md     # this file
```

## Environment variables

| Var | Default | Purpose |
|---|---|---|
| `MAMMA_DATA_DIR` | `gui/var/` | Root of the GUI state. Gitignored. |
| `MAMMA_DB_PATH` | `$MAMMA_DATA_DIR/mamma.sqlite` | Override the SQLite file path directly. |
| `MAMMA_INTERFACE_DIR` | `$MAMMA_DATA_DIR/interface` | Where the GUI keeps capture JSONs, run configs and your presets. |
| `MAMMA_OUTPUT_DIR` | `<repo>/output` | Default for the form's "Output dir" field. An absolute path typed in the form wins. Shared with CLI runs. |
| `MAMMA_LOCAL_USER` | `getpass.getuser()` | The user name stored with each task and used in the log paths. |
| `MAMMA_BIND_HOST` | `127.0.0.1` | Flask bind host. **Do not bind 0.0.0.0** unless the network is trusted: the file APIs accept arbitrary absolute paths. |
| `MAMMA_BIND_PORT` | `8000` | Backend port. For `prod.sh`; in dev mode the Vite proxy expects the backend on 8000. |
| `MAMMA_ALLOWED_ORIGINS` | _empty_ | Comma-separated extra browser origins allowed to call the API, e.g. `http://gpu-box.lan:3000` for a Vite dev server reached by LAN hostname, or the public origin of a reverse proxy that rewrites `Host`. Same-origin requests and loopback dev servers (`localhost`, `127.0.0.1`) are always allowed; other origins get HTTP 403. |
| `MAMMA_DEBUG` | `1` (`dev.sh`), `0` (`prod.sh`) | Flask debug mode (auto-reload + verbose error pages). Only honored by `python app.py` / `dev.sh`; `prod.sh` runs waitress and ignores this. |
| `MAMMA_RERUN_BIN` | _auto-discovered_ | Absolute path to the `rerun` CLI for "open in the native viewer". When unset, the backend looks on `$PATH`, then in `~/{miniforge3,mambaforge,miniconda3,anaconda3}/envs/*/bin/`. |

`MAMMA_*` vars used by the pipeline itself (`MAMMA_SMPLX_LOCKHEAD_MODELS`,
`MAMMA_MA2D_CHECKPOINT`, etc.) are resolved by `inference.env.bootstrap_env()`
in both the Flask process and the spawned runner processes, see the
parent [`INSTALL.md`](../docs/INSTALL.md#customising-paths) and the `.env.local`
override.

## Troubleshooting

### GUI / runner

- **"port 8000 already in use"**: free the port
  (`lsof -ti :8000 | xargs kill`), or serve on another one with
  `MAMMA_BIND_PORT=8001 gui/scripts/prod.sh`. Dev mode needs the backend
  on 8000, because the Vite proxy points there.
- **Where are the logs?** Click a cell in the Tasks matrix: the side panel
  opens the step's `.out` and `.err`. On disk, the logs of a task are in
  `<jobs_log_dir>/<user>/<task_id>/`: `runner.log` for the task and
  `<step>/<sequence>.out|.err` per step. With the shipped presets
  (`jobs_log_dir: output/logs/jobs`, resolved from `gui/backend/`) that is
  `gui/backend/output/logs/jobs/<user>/<task_id>/`.
  The `runner.log` of a cluster task is in
  `gui/var/logs/cluster_tasks/<task_id>/`; its step logs are in the
  profile's workspace.
- **A task stays "Waiting"**: its runner failed to start or crashed. Read
  `runner.log` (see above). A cluster submit that fails shows its reason
  on the task row.
- **A step turns "Failed"**: its process exited with an error. Read the
  step's `.err`.
- **A step fails with `No module named ...` in the GUI-only environment**:
  that environment cannot execute pipeline steps. Run with an engine that
  has the pipeline (the `mamma` conda env, a container) or on a cluster.
- **"This is a development server" warning at startup**: expected with
  `dev.sh` (Werkzeug). `prod.sh` uses waitress and has no such warning.
- **404 on `/api/some-typo`**: in prod mode unknown `/api/*` paths return
  404 instead of the page. Working as intended; check the URL.

### Pipeline conda env build

See the parent [`INSTALL.md`](../docs/INSTALL.md)
for known issues with the CUDA-12.4 build (mismatched cuda-toolkit
versions, missing `NVCC_PREPEND_FLAGS`, etc.).
