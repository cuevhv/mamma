<div align="center">

# MAMMA: Markerless Accurate Multi-person Motion Acquisition

Hanz Cuevas Velasquez<sup>1\*</sup>, Anastasios Yiannakidis<sup>1\*</sup>, Soyong Shin<sup>2</sup>, Giorgio Becherini<sup>1</sup>, Markus Höschle<sup>1</sup>, Joachim Tesch<sup>1</sup>, Taylor Obersat<sup>1</sup>, Tsvetelina Alexiadis<sup>1</sup>, Eni Halilaj<sup>2</sup>, Michael J. Black<sup>1</sup>

<sup>1</sup>Max Planck Institute for Intelligent Systems, Tübingen &nbsp;&nbsp; <sup>2</sup>Carnegie Mellon University

<sup>\*</sup>Equal contribution

![teaser.png](docs/teaser.png)

**[CVPR 2026 Oral]** | [Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Velasquez_MAMMA_Markerless_Accurate_Multi-person_Motion_Acquisition_CVPR_2026_paper.html) | [arXiv](https://arxiv.org/abs/2506.13040) | [Project Page](https://mamma.is.tue.mpg.de/) | [Datasets](https://mamma.is.tue.mpg.de/download.php)

</div>

## News
- [2026-12] v1.1.0: GUI & UX improvements, robustness, animation exports ([changelog](CHANGELOG.md))
- [2026-06] 🎉 MAMMA being presented at CVPR 2026
- [2026-06] Code released (inference + training)


---

## Install

```bash
git clone https://github.com/cuevhv/mamma.git
cd mamma
```

Full env + CUDA + weights setup: **[docs/INSTALL.md](docs/INSTALL.md)**.

```bash
micromamba activate mamma          # or: conda activate mamma
python -m inference doctor         # verify env vars + weight paths
```

The pipeline is zero-config when weights live under `data/`.

---

## Quick demo

Bundled 4-cam example, ~56 MB:

```bash
bash data/download_example.sh                                       # fetches videos to data/mamma_example/
```
```bash
python -m inference run \
  --cfg      configs/examples/presets/quick.yaml \
  --footage  data/mamma_example \
  --seq_name pushing_and_lifting_from_ground \
  --calib    configs/examples/calib/iphones_outdoors.yaml \
  --out-tag  demo -v
```

Outputs land under `output/ma_*/demo/mamma_example/…`.

**Prefer a browser GUI?** Run `bash gui/scripts/dev.sh`, open <http://localhost:3000>, and click **Run demo**. It's the same pipeline but friendlier UX! See [gui/README.md](gui/README.md) for the full guide.

---

## Pipeline

`ma_cap → ma_masks → ma_2d → ma_3d → ma_vis`

| Step       | What it does                                 |
|------------|----------------------------------------------|
| `ma_cap`   | Loads multi-view capture |
| `ma_masks` | Per-person segmentation (SAM + D-FINE)       |
| `ma_2d`    | 2D landmark detection (MammaNet)             |
| `ma_3d`    | Multi-view SMPL-X optimization               |
| `ma_vis`   | Per-camera overlays + interactive scene      |

Entry point: `python -m inference run` (source: [`inference/cli/run.py`](inference/cli/run.py)).

| Argument               | What it is                                                                                  |
|------------------------|---------------------------------------------------------------------------------------------|
| `--cfg`                | Pipeline-configuration YAML: declares which steps run and their hyperparameters. Capture-independent. ([what a preset is + how to modify one](docs/CONFIGS.md)) |
| `--footage`            | Dataset root containing sequence subdirs (use with `--seq_name` + `--calib`). ([layout reference](docs/YOUR-DATA.md#1-lay-out-your-footage)) |
| `--seq_name`           | One sequence subdirectory name under `--footage` to process (one run = one sequence).      |
| `--calib`              | Calibration file (`.yaml` / `.xcp` / OpenCV `.json`); applies to every sequence under `--footage`. ([format reference](docs/YOUR-DATA.md#2-author-the-calibration-file)) |
| `--capture`            | Advanced: capture JSON pointing at footage, calibration, sequences, and camera names, used to iterate over many sequences in one invocation. ([schema reference](docs/YOUR-DATA.md#3-mint-a-capture-descriptor)) |
| `--out-tag`            | Output sub-directory tag under `output/ma_*/<tag>/` (default: `local`).                     |
| `-v`                   | Verbose runner logs.                                                                        |

### Run the pipeline

Three things are needed:

1. A **calibration file** ([how to make one](docs/YOUR-DATA.md#2-author-the-calibration-file))
2. A **folder with your sequence** ([how to set it up](docs/YOUR-DATA.md#1-lay-out-your-footage))
3. A **preset**: use a shipped one: [`quick.yaml`](configs/examples/presets/quick.yaml) (smoke test on a short slice, frames 60–120) or [`full.yaml`](configs/examples/presets/full.yaml) (all frames; `ma_masks` bounds its memory automatically on long clips). Both keep visualizations on. One-off tweaks (TensorRT, extra debug output) are plain per-step flags; see [`docs/CONFIGS.md`](docs/CONFIGS.md) to modify or author your own.

Then:

```bash
python -m inference run \
  --cfg      <path/to/preset>.yaml \
  --footage  <path/to/footage> \
  --seq_name <seq_name> \
  --calib    <path/to/calib>.yaml \
  --out-tag  run01 -v
```

**Alternative: iterate over many sequences in one invocation.** A [capture JSON](docs/YOUR-DATA.md#3-mint-a-capture-descriptor) enumerates sequences, cameras, and the calibration in one file; the runner walks them automatically:

```bash
python -m inference run \
  --cfg     <path/to/preset>.yaml \
  --capture <path/to/capture>.json \
  --out-tag run01 -v
```

**Optional: run on an HTCondor cluster.** If you have an account on a cluster that schedules with HTCondor and that you can reach by SSH, the runner and the GUI can submit the run there and track it from your machine. Requirements and setup: **[docs/CLUSTER.md](docs/CLUSTER.md)**.

### Export to animation formats

Once `ma_3d` has run, export the SMPL-X fit to `.npz` (SMPL-X Blender add-on), `.fbx`, `.abc` (Alembic), `.bvh`, and `.usd`:

```bash
python optimization/export_blender.py \
  --ma-3d-dir  output/ma_3d/run01/<capture> \
  --seq-name   <seq_name> \
  --ma-cap-dir output/ma_cap/run01/<capture> \
  --out-dir    output/export/<seq_name> \
  --formats    npz,fbx,abc,bvh,usd
```

The `.npz` needs nothing beyond the `mamma` env; the rigged formats use a portable Blender and the SMPL-X Blender add-on (one-time downloads, also available from the GUI's **Exporter** tab). All options and conventions: **[docs/EXPORT.md](docs/EXPORT.md)**.

---

## GUI

From the first download to the exported animation, all in the browser. It runs the same pipeline as the command line.

With the GUI you can:

1. **Download the weights and data:** model weights, body models, and the MAMMA datasets.
2. **Add your footage** and its calibration.
3. **Run** a preset and follow each step live, with its logs.
4. **Check the result:** videos and a 3D viewer of the fitted bodies.
5. **Export the animation:** npz, FBX, Alembic, BVH or USD.

![MAMMA GUI](gui/assets/gui_overview.jpg)

```bash
conda activate mamma        # or the GUI-only environment (see the full GUI guide)
gui/scripts/dev.sh          # development mode; then open http://localhost:3000
```

- **First time?** On the **Home** page, click **Run demo**.
- **Full guide:** [`gui/README.md`](gui/README.md) (install, page tour, your own footage, cluster runs, troubleshooting).

---

## MAMMA datasets

The paper's released captures and evaluation data live on the MAMMA project page (free account); the **MammaSyn** synthetic training data is published on [Hugging Face](https://huggingface.co/datasets/Intelligent-Systems/MammaSyn) (gated; accept the license once for instant access).

- **MammaSyn (synthetic training): Hugging Face, default.** Accept the license, then `hf auth login`:

  ```bash
  bash data/download_mamma_syn_hf.sh --hands     # or --interactions / --singles / --all
  ```

- **Captures / eval: MAMMA account.** Register at <https://mamma.is.tue.mpg.de/>, confirm your email, then use the GUI's *MAMMA Datasets* panel (sign in once, click to download) or the shell scripts under [`data/`](data/):

  ```bash
  bash data/download_mamma_dance.sh --bachata --meta --pred --videos_crf24
  ```

Both can also be downloaded from the GUI's *MAMMA Datasets* panel. Per-dataset sizes, video encodings and all script flags are in **[docs/DATASETS.md](docs/DATASETS.md)**.

> Just running on your own footage? You don't need any of this; see [Run the pipeline](#run-the-pipeline) above.

---

## Layout

```
.
├── inference/       runner, step builders, doctor CLI
├── capture/         ma_cap step
├── segmentation/    ma_masks step
├── landmarks/       ma_2d step
├── optimization/    ma_3d step
├── visualization/   ma_vis step
├── configs/         presets + capture manifests
├── data/            body models + weights + datasets (gitignored)
├── output/          run outputs (gitignored)
├── gui/             browser UI (Flask + React)
├── docker/          Docker/Apptainer image for all steps
├── docs/            guides (install, data, configs, export, cluster)
└── scripts/         smoke tests + utilities
```

---

## Citation

```
@inproceedings{cuevas2026mamma,
  title     = {{MAMMA}: {Markerless Accurate Multi-person Motion Acquisition}},
  author    = {Cuevas Velasquez, Hanz and Yiannakidis, Anastasios and Shin, Soyong and Becherini, Giorgio and H{\"o}schle, Markus and Tesch, Joachim and Obersat, Taylor and Alexiadis, Tsvetelina and Halilaj, Eni and Black, Michael J.},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```

## Acknowledgments

MAMMA builds on a number of open-source models, datasets, and tools. We thank their authors for releasing their work openly.

- [**SAM 2**](https://github.com/facebookresearch/sam2) and [**SAM 3**](https://github.com/facebookresearch/sam3): Meta FAIR; segmentation backbones.
- [**D-FINE**](https://github.com/Peterande/D-FINE): person detection (Apache-2.0), run through Hugging Face [transformers](https://github.com/huggingface/transformers).
- [**OpenCLIP**](https://github.com/mlfoundations/open_clip): appearance features for cross-camera identity matching.
- [**SMPL-X**](https://smpl-x.is.tue.mpg.de/): MPI-IS; expressive body model.
- [**ViTPose**](https://github.com/ViTAE-Transformer/ViTPose): pretrained human-pose backbone.
- [**HRNet**](https://github.com/HRNet): alternative pose-estimation backbone.
- [**CameraHMR**](https://camerahmr.is.tue.mpg.de/): MPI-IS; landmark architecture baseline.
- [**BEDLAM**](https://bedlam.is.tue.mpg.de/): MPI-IS; synthetic dataset of humans in motion.
- [**Rerun**](https://rerun.io): interactive 3D scene viewer.
- [**three.js**](https://threejs.org): in-browser 3D viewer of the fitted bodies.
- [**Blender**](https://www.blender.org) and the [**SMPL-X Blender add-on**](https://smpl-x.is.tue.mpg.de/): headless export of rigged animation formats.
- [**Detectron2**](https://github.com/facebookresearch/detectron2): Meta FAIR; vision research library.
- [**PyTorch Lightning**](https://github.com/Lightning-AI/pytorch-lightning), [**Hydra**](https://github.com/facebookresearch/hydra), and [**WebDataset**](https://github.com/webdataset/webdataset): training infrastructure.

## License

For non-commercial scientific research purposes [LICENSE](LICENSE).

For commercial licensing inquiries, contact: [smpl@max-planck-innovation.de](mailto:smpl@max-planck-innovation.de)

## Contact

Questions, bug reports, or other inquiries: [mamma@tue.mpg.de](mailto:mamma@tue.mpg.de).
