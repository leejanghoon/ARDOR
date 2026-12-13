<div align="center">

# ARDOR: Amodal Reachable Disocclusion for Ground-View Active 3D Object Reconstruction

**ACCV 2026**

Janghoon Lee\*, Minse Ha\*, Juyeong Lee, Gyuri Nam, Jong Taek Lee†

Kyungpook National University

\* Equal contribution &nbsp;&nbsp; † Corresponding author

[**Paper**](#) | [**Supplementary**](#) | [**Video**](#)

</div>

---

## Overview

![Overview](Fig_ARDOR.png)

Active 3D object reconstruction is usually studied in aerial, free-orbit, or obstacle-free settings, where a sensor can reach any useful viewpoint. On the ground, occluders hide parts of the target and also block the paths to good viewpoints. In this setting, the next best view is the **reachable view that reveals hidden parts of the target**, not simply the most informative view in free space.

**ARDOR** (Amodal Reachable Disocclusion for Object Reconstruction):

- uses **amodal prediction** to estimate the hidden extent of the target and how it relates to occluders,
- selects views with an **occlusion-aware objective** over **locally feasible** viewpoint candidates,
- comes with two occlusion-centric simulation benchmarks, **Occ-House3K** and **Occ-OmniObject3D**.

Against adapted object-centric NBV baselines, ARDOR improves coverage by **+26.95%p** on Occ-House3K and **+7.31%p** on the held-out Occ-OmniObject3D, and shortens the trajectory by **31.6%** and **29.8%**, respectively.

---

## Main Results

Comparison of CR, CD, and F1 on Occ-House3K and Occ-OmniObject3D. Occ-OmniObject3D is not used for training; it is used only for evaluation. **+ FCS** applies Feasible Candidate Sampling to the baseline. The best and second-best mean results are shown in **bold** and <ins>underline</ins>.

<table>
  <thead>
    <tr>
      <th rowspan="2">Model</th>
      <th colspan="3">Occ-House3K</th>
      <th colspan="3">Occ-OmniObject3D</th>
    </tr>
    <tr>
      <th>CR (%) ↑</th><th>CD (m) ↓</th><th>F1 (%) ↑</th>
      <th>CR (%) ↑</th><th>CD (m) ↓</th><th>F1 (%) ↑</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Random path</td>
      <td>26.80 ± 18.34</td><td>1.43 ± 0.64</td><td>34.00 ± 21.20</td>
      <td>22.10 ± 13.56</td><td>1.69 ± 1.22</td><td>28.60 ± 16.13</td>
    </tr>
    <tr>
      <td>ScanRL</td>
      <td>27.22 ± 17.62</td><td>1.51 ± 0.67</td><td>34.46 ± 19.58</td>
      <td>28.97 ± 14.31</td><td>1.56 ± 0.98</td><td>37.39 ± 15.41</td>
    </tr>
    <tr>
      <td>ScanRL + FCS</td>
      <td><ins>42.63 ± 27.89</ins></td><td>1.30 ± 1.19</td><td><ins>44.51 ± 25.31</ins></td>
      <td><ins>39.97 ± 24.67</ins></td><td>1.35 ± 1.23</td><td><ins>43.35 ± 23.35</ins></td>
    </tr>
    <tr>
      <td>GenNBV</td>
      <td>33.97 ± 16.60</td><td><ins>1.29 ± 0.57</ins></td><td>43.97 ± 18.15</td>
      <td>29.72 ± 13.12</td><td><ins>1.23 ± 0.60</ins></td><td>38.05 ± 14.21</td>
    </tr>
    <tr>
      <td>GenNBV + FCS</td>
      <td>34.52 ± 20.46</td><td>1.38 ± 0.93</td><td>43.50 ± 21.69</td>
      <td>30.50 ± 15.75</td><td>1.31 ± 0.88</td><td>37.90 ± 16.54</td>
    </tr>
    <tr>
      <td><b>ARDOR (Ours)</b></td>
      <td><b>69.58 ± 14.67</b></td><td><b>0.52 ± 0.36</b></td><td><b>62.85 ± 10.07</b></td>
      <td><b>47.28 ± 10.48</b></td><td><b>0.76 ± 0.34</b></td><td><b>47.66 ± 6.70</b></td>
    </tr>
  </tbody>
</table>

CR: Coverage Ratio, CD: Chamfer Distance, F1: F1-score. See the paper for trajectory efficiency (AUC, TL) and ablation studies.

---

## Repository Structure

```
ARDOR/
├── model/
│   ├── ARDOR_env.py        # Genesis-based ground-view active reconstruction environment
│   ├── ARDOR_policy.py     # Actor / Critic / ARDOR policy
│   ├── ARDOR_rnd.py        # RND curiosity module
│   ├── ARDOR_train.py      # Training script
│   └── ARDOR_test.py       # Evaluation script
├── _3D_recon/
│   ├── fusion.py           # TSDF fusion
│   └── utils.py            # Mesh conversion & metrics (Recall / Precision / F1 / CD)
├── uoais/
│   └── infer.py            # UOAIS amodal inference (adapted from UOAIS)
├── _targets/               # Benchmark metadata
│   ├── _50_targets.json                    # Occ-House3K target list
│   ├── _OmniObject3D_house_targets.json    # Occ-OmniObject3D target list
│   ├── _scene_data.json                    # Occluder layout per scene (scene01–scene16)
│   └── _scene_init_pos.json                # Initial sensor azimuth per scene
├── scene_aabb/             # 2D OBB obstacles per scene (for reachability check)
├── scene_utils.py          # Scene building utilities
└── scene_asset.txt         # Download links for occluder assets
```

---

## Installation

### 1. Environment

We tested the code with the following setup:

| Package | Version |
|---|---|
| Python | 3.11 |
| PyTorch | 2.5.1 (CUDA 12.1) |
| Genesis | **0.2.1** |

```bash
conda create -n ardor python=3.11 -y
conda activate ardor

# PyTorch
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# Other dependencies
pip install numpy scipy opencv-python pillow matplotlib imageio \
            trimesh open3d scikit-image numba tensorboard
```

### 2. Genesis

ARDOR was developed with **Genesis v0.2.1**. Genesis has changed a lot since then, so newer versions may not work. Please install this exact version:

```bash
pip install genesis-world==0.2.1
```

> ARDOR uses the default rasterizer, so you do **not** need to build LuisaRender (the ray tracer).

### 3. UOAIS (Amodal Instance Segmentation)

ARDOR uses [UOAIS](https://github.com/gist-ailab/uoais) for amodal prediction. Install UOAIS and its dependencies (Detectron2, AdelaiDet) by following the [official instructions](https://github.com/gist-ailab/uoais#getting-started).

```bash
git clone https://github.com/gist-ailab/uoais.git
# Follow the UOAIS installation guide (detectron2, adet, foreground_segmentation, ...)
```

After installing, copy our `uoais/infer.py` into the UOAIS repository so that it can be imported as `uoais.tools.infer`, and add the UOAIS root to your `PYTHONPATH`:

```bash
cp ARDOR/uoais/infer.py uoais/tools/infer.py
export PYTHONPATH=/path/to/uoais:$PYTHONPATH
```

### 4. Amodal Model Weight

We release the UOAIS weight fine-tuned on our amodal dataset built from all training scenes (see the supplementary material for how the dataset was built).

| Model | Description | Download |
|---|---|---|
| `model_all_scene.pth` | UOAIS fine-tuned on the ARDOR amodal dataset (all scenes) | [link](#) |

> **Note:** We do **not** release trained ARDOR policy checkpoints. Please train the policy with the commands in [Training](#training).

---

## Data Preparation

Because of license restrictions, **we do not redistribute any 3D assets**. Please download them from the original sources.

### 1. Target Objects

| Benchmark | Source | Metadata |
|---|---|---|
| Occ-House3K | [House3K](#) | `_targets/_50_targets.json` |
| Occ-OmniObject3D | [OmniObject3D](https://omniobject3d.github.io/) (house category) | `_targets/_OmniObject3D_house_targets.json` |

Place the target meshes under the `_targets/` directory so that each `file_path` in the JSON files resolves correctly, e.g.:

```
_targets/
├── Set_A/BAT1_SETA_HOUSE9.glb                       # House3K
├── ...
└── house_set/house_001/Scan/simplified_mesh.obj     # OmniObject3D
```

### 2. Occluder Assets

The occluders used in the 16 scenes come from Sketchfab and Fab. **Please download them by following the links in [`scene_asset.txt`](scene_asset.txt).** Convert each asset to `.glb` and rename it to match the `file_path` field in `_targets/_scene_data.json` (e.g., `truck.glb`, `a_pile_of_clay.glb`).

```
external_asset/
├── _occluders/
│   ├── truck.glb
│   ├── a_pile_of_clay.glb
│   └── ...
└── house/
    └── grass.jpg          # ground texture
```

> Please follow each asset's license on Sketchfab / Fab.

---

## ⚠️ Path Configuration

The code contains **hard-coded absolute paths** from our development environment. **Please change them to match your local setup** before running.

| File | Line | Hard-coded path | Description |
|---|---|---|---|
| `model/ARDOR_env.py` | 12 | `/workspace/Workspace/Genesis/` | Genesis source path (can be removed if Genesis is installed via pip) |
| `model/ARDOR_env.py` | 19 | `/_targets/_scene_init_pos.json` | Initial sensor azimuth |
| `model/ARDOR_env.py` | 366 | `/scene_aabb/obb_obstacles_{scene_num}.json` | 2D obstacles |
| `model/ARDOR_env.py` | 371 | `/amodal_model/model_all_scene.pth` | Amodal model weight |
| `model/ARDOR_train.py` | 313 | `/uoais/configs/amodal_config.yaml` | UOAIS config |
| `model/ARDOR_train.py` | 316 | `/uoais/foreground_segmentation/rgbd_fg.pth` | CG-Net weight (unused by default, `use_cgnet=False`) |
| `scene_utils.py` | 175 | `/external_asset/_occluders` | Occluder assets |
| `scene_utils.py` | 195, 211 | `/_targets/*.json` | Target lists |
| `scene_utils.py` | 298, 419, 546 | `/_targets/{target_path}` | Target meshes |
| `scene_utils.py` | 313, 437, 565 | `/external_asset/house/grass.jpg` | Ground texture |
| `scene_utils.py` | 325, 445, 573 | `/_targets/_scene_data.json` | Scene layouts |

Paths like `_3D_recon` are imported relative to the working directory, so **run all commands from the repository root.**

---

## Training

ARDOR is trained **per scene** (scenes 1–16).

```bash
python -m model.ARDOR_train \
    --exp_name ardor \
    --scene 1 \
    --num_episodes 4000 \
    --epi_cnt 50 \
    --save_interval 200 \
    --device 0
```

| Argument | Default | Description |
|---|---|---|
| `--exp_name` | `final_PER_no_near_target` | Experiment name |
| `--scene` | – | Scene index (1–16) |
| `--num_episodes` | 4000 | Number of training episodes |
| `--epi_cnt` | 50 | Episodes per (scene, house) before switching target |
| `--save_interval` | 200 | Checkpoint save interval |
| `--resume_path` | None | Checkpoint path to resume training |
| `--device` | `1` | GPU index |
| `--viewer` | False | Open the Genesis viewer |

Checkpoints and TensorBoard logs are saved to `logs/{exp_name}_{scene}/`.

To train all scenes:

```bash
for s in $(seq 1 16); do
    python -m model.ARDOR_train --exp_name ardor --scene $s --device 0
done
```

---

## Evaluation

```bash
python -m model.ARDOR_test \
    --exp_name ardor \
    --scenes 1 2 3 \
    --episodes_per_house 3 \
    --max_steps 100 \
    --save_dir ./results \
    --device 0
```

The evaluation script loads `logs/{exp_name}_{scene}/cfg.pkl` and picks a checkpoint from the same directory in this order:
`CR_reached_model_ep*.pth` → `BestCR_model_ep*.pth` → `Best_reward=*.pth` → `model_final.pth` → `model_ep*.pth`.

| Argument | Default | Description |
|---|---|---|
| `--exp_name` | `""` | Experiment name (same as training) |
| `--scenes` | – | Scene indices to evaluate (e.g., `3 4 7` or `3,4,7`) |
| `--episodes_per_house` | 3 | Episodes per target object |
| `--max_steps` | 100 | Max steps per episode |
| `--save_dir` | `./qualitative_results` | Output directory |
| `--depth_noise` | False | Add depth noise during evaluation |
| `--device` | `1` | GPU index |

Results (Recall / Precision / F1 / Chamfer Distance, per-episode JSON, and reconstructed meshes) are saved to `{save_dir}/{exp_name}_scene{scene}/`.

### Occ-House3K vs. Occ-OmniObject3D

The default evaluation runs on **Occ-House3K**. To evaluate on **Occ-OmniObject3D**, edit `model/ARDOR_env.py`:

1. **Target list** (around L118–L133): comment out the House3K `house_list` block and uncomment the OmniObject3D block.
2. **Scene builder** (around L350–L355): replace `test_scene_build_house3k(...)` with `test_scene_build_omniobject3d(...)`.

---

## Citation

```bibtex
@inproceedings{lee2026ardor,
  title     = {ARDOR: Amodal Reachable Disocclusion for Ground-View Active 3D Object Reconstruction},
  author    = {Lee, Janghoon and Ha, Minse and Lee, Juyeong and Nam, Gyuri and Lee, Jong Taek},
  booktitle = {Proceedings of the Asian Conference on Computer Vision (ACCV)},
  year      = {2026}
}
```

---

## Acknowledgements

This project builds on the following works:

- [Genesis](https://github.com/Genesis-Embodied-AI/Genesis): physics simulation & rendering
- [UOAIS](https://github.com/gist-ailab/uoais): unseen object amodal instance segmentation
- [tsdf-fusion-python](https://github.com/andyzeng/tsdf-fusion-python): TSDF fusion
- [House3K](#) and [OmniObject3D](https://omniobject3d.github.io/): target object datasets

## License

This project is released under the [MIT License](LICENSE). Third-party components are subject to their own licenses. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). UOAIS-derived code is licensed for **non-commercial use only**.
