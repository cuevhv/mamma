# Running on an HTCondor cluster

MAMMA can submit a pipeline run to a remote compute cluster as an HTCondor DAG, from the GUI or the
command line, and track it from your machine. This is optional: by default every step runs locally.

The feature is built for **HTCondor** clusters reached **over SSH**. It works only if you have an
account on such a cluster; it does not create or rent compute anywhere.

## Quick start: submit from the GUI

Your machine only drives the cluster, so it needs neither the pipeline environment nor a GPU. A
small Python environment for the GUI is enough, next to `ssh` and `rsync`.

1. **Code and GUI environment** (Python 3.11 or 3.12, about 1.5 GB), plus Node 20 for the web
   interface:

   ```bash
   git clone https://github.com/cuevhv/mamma.git && cd mamma
   python3.11 -m venv .venv-gui && . .venv-gui/bin/activate
   pip install -r requirements/requirements-gui.txt -c requirements/constraints.txt
   ```

2. **Start the GUI:** `bash gui/scripts/dev.sh`, then open <http://localhost:3000>.
3. **Model files:** download them to `data/` as in [INSTALL.md](INSTALL.md) §2 (the *Pipeline
   assets* panel on the Home page, or the scripts under `data/`). Each submit copies them to the
   cluster, together with the Hugging Face models the run needs.
4. **Cluster profile:** New Task, Global section, Engine: *cluster (HTCondor, over SSH)*, add a
   profile and press *Save & test*. [Requirements](#requirements) lists what the cluster must offer.
5. **Capture:** create it from footage and calibration that are on the cluster's storage. The GUI
   reads the footage folder to list the sequences, so the folder must be visible on your machine,
   for example with the cluster filesystem mounted. If your machine mounts it under another path
   than the cluster uses, see [Storage mounted under a different path](#storage-mounted-under-a-different-path).
6. **Submit:** start the task with the profile as the engine and follow it on the Tasks board.

This environment drives runs but cannot execute pipeline steps: those need the full pipeline
environment ([INSTALL.md](INSTALL.md)). A step run locally in the GUI environment fails on a missing
package, for example `No module named 'loguru'`.

## Requirements

- **HTCondor.** The cluster schedules jobs with HTCondor, and its login node provides
  `condor_submit_dag`, `condor_q` and `condor_rm` (or `condor_submit_dag_bid` for sites that use
  bidding). Other schedulers (Slurm, PBS, LSF, Kubernetes) are not supported.
- **SSH access.** You can log in to the cluster's login node from the machine running MAMMA, with
  your SSH keys or ssh-agent. Clusters that need a password or 2FA work through a one-time
  `python -m inference cluster connect <profile>` session in a terminal. MAMMA never asks for or
  stores a password. With no login open, *Save & test* shows that command; the GUI never
  leaves ssh waiting for a password.
- **A shared workspace.** A folder of yours on the cluster's shared filesystem, visible from the
  login node and every execute node. MAMMA copies its code there (rsync) and writes run configs,
  logs and outputs under it.
- **The pipeline environment on the execute nodes.** Usually the MAMMA Apptainer image (see
  [docker/README.md](../docker/README.md)); a conda env or Docker image the nodes can use also
  works. The image's CUDA extensions need GPUs with compute capability 8.0 or newer. For a conda
  env, build it inside a GPU job ([INSTALL.md](INSTALL.md) §1c) and set the profile's `activate` to a
  line that puts `conda` on `PATH`, e.g. `source ~/miniconda3/etc/profile.d/conda.sh`: jobs start
  without your shell startup files.
- **Model files.** Download them on your machine as in [INSTALL.md](INSTALL.md). Each submit copies
  the SAM 2 and landmark checkpoints, the SMPL-X body model, the VPoser prior and the downsampled
  vertices to `<workspace>/repo/data/`, sending only files that are missing or differ. Your local
  copy wins and nothing is deleted on the cluster. The first submit uploads about 3 GB.
  A landmark checkpoint of your own, named by an absolute path, is handled the same way: used where
  it is when the cluster reads that path, otherwise copied once to `<workspace>/repo/data/weights/ma_2d/custom/`.
- **Hugging Face models.** The models ma_masks loads from the Hugging Face cache (CLIP, the D-FINE
  person detector, and SAM 3 for the SAM 3 segmenters) are copied the same way, from your machine's
  cache to `<workspace>/repo/data/hf_cache/`. Only the ones the run uses are copied, and the jobs
  load them from that folder, so the compute nodes need no internet access and nothing is written
  to your home folder on the cluster. A model that is on neither side is downloaded to your machine
  first; SAM 3 needs approved access and `hf auth login` for that. `--no-sync` skips all copies.
- **Footage on the cluster.** Footage, calibration and the rest of `data/` and `output/` are never
  copied. Point the capture at footage and calibration paths that exist on the cluster. A submit
  checks this first and stops, naming the path, when the cluster does not see them.
- **`python3` on the login node**, for MAMMA's small job wrapper (standard library only).

## Set up a cluster profile

A profile stores how to reach the cluster and how to run there. Profiles live on your machine in
`~/.config/mamma/clusters/`, never in the repository.

- **GUI:** New Task, Global section, Engine: *cluster (HTCondor, over SSH)*, then add a profile.
- **CLI:**

```bash
python -m inference cluster add my-cluster --host login.example.edu --username you \
    --workspace-root /shared/you/mamma-workspace \
    --engine apptainer --sif-path /shared/containers/mamma.sif --flavor standard
python -m inference cluster test my-cluster      # checks SSH, HTCondor, workspace and environment
```

Use `--flavor standard` (plain `condor_submit_dag`) unless your site submits through
`condor_submit_dag_bid`. A profile's `resources` map sets per-step requests: GPUs, memory,
`max_jobs`, `min_cuda_capability` / `max_cuda_capability`, and `exclude_machines` for broken hosts.
`min_cuda_memory` (MB; default 24000 for ma_masks and ma_3d) sets the smallest GPU a step may use.
If ma_3d runs out of GPU memory on a large capture (many cameras, several people, long clips), raise
it for that step, for example to `45000` to require 80 GB cards:

```yaml
resources:
  ma_3d:
    min_cuda_memory: 45000
```

GPU steps start the container with `--nv`, and add `--nvccli` when `nvidia-container-cli` is
installed on the node and a short start-up check with it succeeds there (about half a second per
job). On nodes where the tool is installed but fails, typically with
`nvidia-container-cli: ldcache error`, the step runs with `--nv` alone and says so in its log. There
is nothing to set. To skip the check, force a mode for one step or for all of them:

```yaml
resources:
  default:
    nvccli: false
```

## Storage mounted under a different path

Your machine may mount the cluster's storage under another path than the cluster uses: the cluster
sees `/shared/...`, your laptop sees `/Volumes/shared/...`. Tell the profile which folders are the
same one:

- **GUI:** in the cluster profile, *Shared folders*: the folder as the cluster sees it, and the
  same folder as this machine sees it. *Save & test* checks that both show the same content.
- **Profile file** (`~/.config/mamma/clusters/<name>.yaml`):

```yaml
path_map:
  - cluster: /shared
    local: /Volumes/shared
```

On your machine you then use the local path everywhere: for a capture's footage and calibration,
and for an output folder. A submit writes these paths as the cluster sees them into what it
uploads. A cluster run's outputs and logs are stored under the local path, so they open in the GUI
as usual. The profile's workspace stays written as the cluster sees it.

- Runs submitted before the folders were added keep the paths they were stored with.
- A profile with shared folders is not read by MAMMA versions older than this feature.
- Re-running later steps of a cluster run on your machine, or the reverse, still needs the same
  path on both sides: the first step's results store the footage path of the side that ran it.

## Submit and follow a run

- **GUI:** choose the profile as the engine and start the task. The Tasks board shows each step and
  sequence as the cluster runs it; logs and outputs open from the GUI when the workspace is also
  mounted locally. While the submit copies code and model files, the task row says so; if the
  submit fails, the row shows the reason.
- **CLI:**

```bash
python -m inference submit-remote --profile my-cluster \
    --cfg configs/examples/presets/full.yaml --capture my_capture.json --watch
```

The steps run in the profile's environment (its image or conda env), whatever engine the preset
names for this machine.

`--dry-run` builds the DAG on the cluster without submitting it. With ma_masks camera fan-out
(`ma_masks.fanout_cameras`), each camera runs as its own cluster job and a final job runs the identity repair
and the collage.
