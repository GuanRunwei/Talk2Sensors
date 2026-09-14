# Talk2Sensors: Text-Guided Multi-Sensor Fusion for 3D Object Detection

**Talk2Sensors** is a research codebase for **text-guided multi-sensor 3D object detection**, built on top of [FUTR3D](https://arxiv.org/abs/2203.10642) and [mmdetection3d](https://github.com/open-mmlab/mmdetection3d). It extends multi-modal (camera + LiDAR + radar) detection with **natural-language supervision**: referring expressions are used to modulate how the detector fuses information from different sensors, and to ground objects in 3D space. The framework is evaluated on the [View-of-Delft (VoD)](https://github.com/tudelft-iv/view-of-delft-dataset) automotive dataset.

## Highlights

- **Multi-sensor fusion.** Camera, LiDAR, and radar branches are fused in a unified FUTR3D-style query-based detector over the VoD dataset.
- **Text guidance.** Two interchangeable text encoders — **CLIP** (`clip-vit-base-patch32`) and **ALBERT** (`albert-base-v2`) — embed natural-language queries and condition the detector.
- **Learnable sensor gating.** Several gating mechanisms control *how much each sensor is trusted per query*, producing interpretable per-query sensor-weight maps:
  - `adaptive` — adaptive per-query sensor weighting.
  - `dynamic_gated` — dynamic text-to-gate selection.
  - `sparse_cross` — sparse cross-attention across modalities.
- **Referring-based grounding.** Built on the [Mono3DVG](https://github.com/ZhanYang-nwpu/Mono3DVG) line of work for 3D visual grounding, with referring-expression prompts as the natural-language interface.

## Model Variants

| Text encoder | Gate variant | Sensor inputs | Config directory |
|--------------|--------------|---------------|------------------|
| CLIP / ALBERT | baseline / `adaptive` / `dynamic_gated` / `sparse_cross` | LiDAR / camera / LiDAR+camera | [`plugin/futr3d/configs/Mono3DVG/`](plugin/futr3d/configs/Mono3DVG/) |
| CLIP | prompt-gated (`gate1`) | LiDAR / camera / radar / combinations | [`plugin/futr3d/configs/prompt_cam_lidar_radar/`](plugin/futr3d/configs/prompt_cam_lidar_radar/) |
| CLIP / ALBERT | two-phase text-guided fusion | LiDAR + radar + camera | [`plugin/futr3d/configs/prompt_cam_lidar_radar/two_phase_*`](plugin/futr3d/configs/prompt_cam_lidar_radar/) |
| — | (modality baselines, no text) | LiDAR / radar / camera / LiDAR+camera / LiDAR+radar+camera | [`plugin/futr3d/configs/{lidar_only,lidar_cam,radar_only,cam_radar,cam_radar_lidar}/`](plugin/futr3d/configs/) |

## Installation

The codebase follows the standard [mmdetection3d](https://github.com/open-mmlab/mmdetection3d) (v1.0.0rc6) + [FUTR3D](https://github.com/TRI-ML/FUTR3D) installation.

<details>
<summary>Click to expand installation steps</summary>

1. **Create a conda environment** (Python 3.8, PyTorch 1.10, CUDA 11.x):

   ```bash
   conda create -n futr3d python=3.8 -y
   conda activate futr3d
   pip install torch==1.10.0+cu113 -f https://download.pytorch.org/whl/torch_stable.html
   ```

2. **Install mmcv / mmdet / mmdet3d**:

   ```bash
   pip install mmcv-full==1.7.0 mmdet==2.28.0
   pip install -e .          # builds and installs mmdet3d (this repo) in editable mode
   ```

   > **Note:** `setuptools==60.x` is known to conflict with `torch.utils.tensorboard` (missing `distutils.version`). If you hit this, either pin `setuptools<60` or comment out the `TensorboardLoggerHook` in [`configs/_base_/default_runtime.py`](configs/_base_/default_runtime.py).

3. **Download pretrained encoders** and place them at the repository root:

   ```bash
   # CLIP text encoder
   git clone https://huggingface.co/openai/clip-vit-base-patch32
   # ALBERT text encoder
   git clone https://huggingface.co/albert-base-v2
   ```

   Update `CLIP_DIR` / `ALBERT_DIR` in the config files if your paths differ from the repo root.

4. **Add the repo to `PYTHONPATH`**:

   ```bash
   export PYTHONPATH="$(pwd):$PYTHONPATH"
   ```

</details>

## Data Preparation

### 1. View-of-Delft (VoD) raw data

The raw sensor data (synchronized LiDAR, stereo camera, and 3+1D radar frames) is distributed by the TU Delft Intelligent Vehicles group.

- **Official website / documentation:** <https://tudelft-iv.github.io/view-of-delft-dataset/>
- **GitHub repository (devkit + instructions):** <https://github.com/tudelft-iv/view-of-delft-dataset>
- **Access request:** the dataset is released under a research-use license and requires a (free) access request at <https://viewofdelft-dataset.tudelft.nl/>. After approval you will receive password-protected download link(s).

> The VoD dataset contains 8,600+ synchronized frames with 123,000+ 3D bounding-box annotations across `Pedestrian`, `Cyclist`, and `Car` classes.

### 2. Talk2Sensors annotations

The text annotations (natural-language referring prompts) and the preprocessed `*_infos*.pkl` files used by this project are hosted on **Baidu Netdisk**:

> **[Baidu Netdisk link — to be added]**
>
> 提取码 (extraction code): **[to be added]**

<!-- TODO: fill in the Baidu Netdisk link and extraction code above. -->

### 3. Expected directory layout

```
talk2sensors/
├── data/
│   └── vod/
│       ├── lidar/              # LiDAR point clouds + KITTI-style labels (from VoD)
│       ├── radar/              # radar frames (from VoD)
│       ├── radar_3frames/      # 3-frame radar aggregation (from VoD)
│       └── radar_5frames/      # 5-frame radar aggregation (from VoD)
│       ├── kitti-prompt_infos_train.pkl            # from Baidu Netdisk
│       └── kitti-prompt_infos_val_talk2sensors.pkl # from Baidu Netdisk
└── ...
```

## Training

Single-GPU training:

```bash
export PYTHONPATH="$(pwd):$PYTHONPATH"
CUDA_VISIBLE_DEVICES=0 python tools/train.py plugin/futr3d/configs/prompt_cam_lidar_radar/clip-gate1-prompt_lidar_talk2sensors.py --gpu-id 0
```

Multi-GPU (distributed) training:

```bash
python -m torch.distributed.launch --nproc_per_node=4 \
    tools/train.py plugin/futr3d/configs/prompt_cam_lidar_radar/two_phase_clip_lidar_radar_cam.py \
    --work-dir work_dirs/two_phase_clip_lidar_radar_cam --launcher pytorch
```

Checkpoints and logs are written under `work_dirs/<config-name>/`.

## Evaluation

```bash
python tools/test.py <config> <checkpoint.pth> --eval bbox
```

To reproduce the official VoD benchmark numbers, use the devkit's evaluation protocol (see the [view-of-delft-dataset](https://github.com/tudelft-iv/view-of-delft-dataset) repo):

```bash
python tools/test.py <config> <checkpoint.pth> \
    --format-only --eval-options submission_prefix=<prefix>
# then evaluate <prefix>pts_bbox/ with vod.evaluation.Evaluation
```

## Project Structure

```
talk2sensors/
├── plugin/futr3d/            # FUTR3D model, backbones, heads, and text-guided fusion modules
│   ├── models/detectors/futr3d.py
│   ├── models/utils/futr3d_attention.py   # sensor gating + text cross-attention
│   └── configs/              # all experiment configs (see "Model Variants")
├── mmdet3d/                  # mmdetection3d (extended with Talk2Sensor/Mono3DVG datasets)
│   └── datasets/talk2sensor_dataset.py
├── configs/                  # mmdet3d base configs
├── tools/                    # train/test entry points + data converters
│   ├── train.py / test.py
│   ├── create_data.py
│   └── data_converter/
├── demo/                     # demo scripts
└── docker/                   # serving/deployment
```

## Acknowledgements

This project builds upon the following open-source works:

- [FUTR3D](https://github.com/TRI-ML/FUTR3D) — a unified sensor-agnostic 3D detection framework.
- [mmdetection3d](https://github.com/open-mmlab/mmdetection3d) — 3D detection toolbox.
- [Mono3DVG](https://github.com/ZhanYang-nwpu/Mono3DVG) — 3D visual grounding in monocular images (AAAI 2024), the base for our referring-based text guidance.
- [View-of-Delft (VoD) dataset](https://github.com/tudelft-iv/view-of-delft-dataset) — multi-modal automotive dataset.

## License

This project is released under the [Apache License 2.0](LICENSE). The VoD dataset and the Talk2Sensors annotations are subject to their own respective licenses.
