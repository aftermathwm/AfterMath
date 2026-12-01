<div align="center">

# AfterMath

### Predicting 3D World Motion from Human and Robot Actions

<p>
<a href="https://aftermathwm.github.io/"><img src="https://img.shields.io/badge/Project_Page-aftermathwm.github.io-4A90E2?logo=googlechrome&logoColor=white" alt="Project page"></a>
<a href="https://huggingface.co/MichaelYe/aftermath"><img src="https://img.shields.io/badge/🤗_Hugging_Face-Model-F59500" alt="Model"></a>
<a href="https://github.com/aftermathwm/AfterMath/tree/trainium"><img src="https://img.shields.io/badge/AWS_Trainium-Branch-FF9900" alt="Trainium branch"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-CC_BY--NC_4.0-2EA44F" alt="License: CC BY-NC 4.0"></a>
</p>

[Suyu Ye](https://suyuye.com/)<sup>&#42;</sup>, [Yash Jangir](https://offjangir.github.io/)<sup>&#42;</sup>, [Tianmin Shu](https://www.tshu.io/), [Homanga Bharadhwaj](https://homangab.github.io/)

Johns Hopkins University &nbsp;&nbsp; <sup>&#42;</sup>Equal contribution

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logos/jhu-white.svg">
  <img src="assets/logos/jhu.png" height="44" alt="Johns Hopkins University">
</picture>

</div>

![AfterMath overview](assets/teaser.png)

Aftermath predicts 3D scene-point trajectories from an observed image and a human or robot action. Run it from a human RGB clip, or supply an image and your own 22 posed meshes. Both paths use the same accelerated forecaster and write a playable side-by-side review.

Train the human, robot, or joint model with the [GPU training guide](TRAINING.md). For Trainium inference, training and data preparation, use the [Trainium branch](https://github.com/aftermathwm/AfterMath/tree/trainium).

## Run from an RGB clip

After the one-time setup below, a human recording is the only per-example input.

```sh
aftermath-run --video demo.mp4 --variant human --output-dir outputs/demo
```

The scene encoder sees only the first RGB frame and a pointmap estimated from that frame. The clip supplies the **action**. Aftermath samples 22 poses, detects the left and right hands with WiLoR, fits temporal MANO meshes with HaWoR, and refines their placement using reconstructed camera geometry, SAM 3 hand masks and bidirectional RAFT flow. It brings the fitted poses into the first camera before encoding the action. Ambiguous or missing detections leave the affected hand absent. If the clip has too little visible hand/depth support for registration, the command reports the fitting error. A short clip covering a single action works well as input. Choose the human or joint checkpoint for this mode.

## Run from a frame and hand inputs

```sh
aftermath-run --frame frame.png --hands hands.npz --variant human --output-dir outputs/posed
```

Use the `frame.png` and `hands.npz` exported by a previous run, or supply your own meshes in the **fixed camera coordinates of the image**. The left slot is 0 and the right slot is 1. Each occupied slot needs `vertices_0` or `vertices_1` with shape (22, V, 3) and corresponding triangular `faces_0` or `faces_1` with shape (F, 3). Supply a boolean `hand_present` array with shape (22, 2). The first pose corresponds to the input image. Optional `times_seconds` gives the 22 increasing action timestamps. For a robot, use the robot or joint checkpoint and supply posed arm and gripper meshes in the same format.

An exported bundle already contains the aligned XYZ map, camera intrinsics, timeline and query pixels. With an external mesh-only bundle, the command estimates depth from the image and aligns its scale to the visible first-pose mesh. For calibrated inputs, supply `--geometry camera.npz` with `intrinsics` (3 × 3 in original-image pixels) and `depth` (H × W) or `xyz` (H × W × 3), in mesh units. You can also include these fields in `hands.npz`. If the hand only enters later, supply geometry or a known `--depth-scale` for monocular depth. Monocular reconstruction uses relative scene units unless you provide a metric reference.

## Review the result

Open `index.html` or play `review.mp4` in the output folder. Clip mode shows the original recording on the left at its source timing. Frame mode shows the supplied image there. Both show the first frame on the right with animated meshes and colored predicted point trails. The default query grid spans the visible scene outside the initial mesh, at 24-pixel spacing on the 576 × 320 model input. Use `--mask object.png` to restrict the grid to nonzero pixels of a first-frame object mask, or change the density with `--grid-stride`.

| Output | Contents |
| --- | --- |
| `frame.png`, `hands.npz` | Original observation and registered action, ready to replay |
| `observation.npz`, `surfaces.npz` | Model-ready observation and encoded action |
| `tracks.npz` | XYZ trajectories (22 × N × 3), model and original query pixels, and timestamps |
| `review.mp4`, `index.html` | H.264 side-by-side video and a local viewer |

## One-time setup

Use Python 3.10 or later with CUDA-enabled PyTorch, matching TorchVision, and a BF16-capable NVIDIA GPU. For RGB video or estimated depth, install the video extra in a virtual environment. The extra includes the runtime for reading the published WiLoR, HaWoR and legacy MANO files. Sign into Hugging Face with access to the Aftermath, VGGT-Ω and SAM 3 weights. For replay with supplied geometry, `python -m pip install '.[review]'` is sufficient. [Aftermath checkpoints](https://huggingface.co/MichaelYe/aftermath), [VGGT-Ω](https://huggingface.co/facebook/VGGT-Omega), [SAM 3](https://huggingface.co/facebook/sam3).

```sh
python -m pip install '.[video]'
hf auth login
```

For automatic hand fitting, install the upstream HaWoR code and assets once. From the Aftermath checkout, run

```sh
git clone https://github.com/ThunderVVV/HaWoR.git weights/HaWoR
git -C weights/HaWoR checkout 66c7d4108d58a716deccd192cb7645170cdc7bd7
hf download ThunderVVV/HaWoR hawor/checkpoints/hawor.ckpt hawor/model_config.yaml \
  --revision da6335f47f9806308992d5ae1002a4cc5f7252c2 --local-dir weights/HaWoR/weights
hf download rolpotamias/WiLoR pretrained_models/detector.pt --repo-type space \
  --revision 99fe3d7acff8104ecca1055df7467709506c2fa6 --local-dir weights/wilor
mkdir -p weights/HaWoR/weights/external weights/HaWoR/_DATA/data/mano weights/HaWoR/_DATA/data_left/mano_left
cp weights/wilor/pretrained_models/detector.pt weights/HaWoR/weights/external/detector.pt
cp mano/models/MANO_RIGHT.pkl weights/HaWoR/_DATA/data/mano/MANO_RIGHT.pkl
cp mano/models/MANO_LEFT.pkl weights/HaWoR/_DATA/data_left/mano_left/MANO_LEFT.pkl
```

The hand worker verifies the published WiLoR detector and HaWoR checkpoint fingerprints. Alternate HaWoR weights must be a tensor-only state dictionary compatible with the model configuration. Supply MANO files from the licensed distribution.

The last two commands assume you extracted your licensed MANO files into `mano/models/`. If HaWoR is already installed, point `--hawor-root` or `AFTERMATH_HAWOR_ROOT` at its checkout. An existing HaWoR environment can be selected with `--hand-python`. For offline use, `aftermath-run --help` lists local weight overrides for each stage. [MANO models and terms](https://mano.is.tue.mpg.de/), [HaWoR](https://github.com/ThunderVVV/HaWoR).

## Run a project gallery example

The 30 gallery clips include prepared model inputs and the 22 corresponding frames from the source recording. Choose a clip by its gallery ID. The runner selects the human or robot checkpoint for that clip. [Gallery catalog](examples/gallery.tsv)

From the repository root, install the review dependencies and run a forecast. New forecasts require access to the Aftermath and TrackCraft3r weights.

```sh
python -m pip install '.[review]'
python examples/run_gallery.py ood_human_01 --device cuda
```

Open `outputs/ood_human_01/index.html` or play `review.mp4`. The left panel shows the sampled recording. The right panel overlays the predicted object tracks and the supplied hand or robot surface points on the first frame. Use `ood_robot_01` to try a robot action, or `--output-dir PATH` to choose a new output directory.

If you already ran the low-level `aftermath` command and have its `tracks.npz`, render that forecast on CPU using the same gallery ID. This skips model loading and inference.

```sh
python examples/run_gallery.py ood_human_01 --tracks tracks.npz --output-dir outputs/my-review
```

| Gallery output | Contents |
| --- | --- |
| `review.mp4`, `index.html` | Side-by-side forecast and local video viewer |
| `frame.png` | Lossless first-frame RGB observation at model resolution |
| `tracks.npz` | XYZ predictions, query pixels in the 576 × 320 gallery image, 22 source frame indices and playback times |
| `observation.npz`, `surfaces.npz` | Prepared observation and encoded action for replay with the low-level CLI |

Gallery actions are stored as encoded surfaces. The video and posed-mesh workflows above also export their original triangle meshes as `hands.npz`. For these held-out inference and visualization examples, the manifest lists the query counts, input checksums, camera intrinsics and timing source. [Gallery manifest](examples/gallery/manifest.json)

## Run the low-level example

Use Python 3.10 or later with CUDA-enabled PyTorch and a BF16-capable NVIDIA GPU. The example generates a small synthetic scene and a moving mesh locally. From the repository root, run

```sh
python -m pip install '.[mesh]'
python examples/make_clip.py clip.npz
aftermath-prepare clip.npz --output-dir prepared
aftermath --variant joint --observation prepared/observation.npz \
  --surfaces prepared/surfaces.npz --output tracks.npz
```

Choose `human`, `robot`, or `joint` with `--variant`. The first forecast downloads the selected Aftermath checkpoint (5.49 GB) and the shared TrackCraft3r weights (17.76 GB). Mesh preparation downloads the TripoSG VAE (0.97 GB) on first use. The downloads use pinned revisions and the standard Hugging Face cache. While the Aftermath repository is private, sign in with a Hugging Face account that has read access. [Aftermath checkpoints](https://huggingface.co/MichaelYe/aftermath)

For offline inference, supply `--checkpoint weights/checkpoint_joint.safetensors --base weights/trackcraft3r/model.safetensors` on the forecast command and `--mesh-weights weights/triposg/vae/diffusion_pytorch_model.safetensors` on the preparation command. All paths are caller-supplied. Both commands accept `--device cuda:0`.

## Prepare an RGB/XYZ scene and posed meshes

`aftermath-prepare` reads a NumPy NPZ containing the following arrays. All XYZ coordinates and mesh vertices must use the **same fixed frame-zero camera coordinates and units**. Back-project a depth image with its camera intrinsics to obtain XYZ. Provide fitted meshes or a posed robot model for the proposed action.

| Array | Shape | Meaning |
| --- | --- | --- |
| `rgb` | H × W × 3 | Observed RGB image, uint8, RGB channel order |
| `xyz` | H × W × 3 | Floating-point XYZ at the corresponding image pixels. Use NaN for missing geometry |
| `query_uv` | N × 2 | Frame-zero pixels to follow, in original-image (x, y) order, with valid depth |
| `hand_present` | 22 × 2 | Boolean presence for each pose and slot |
| `vertices_0`, `vertices_1` | 22 × V × 3 per slot | Posed vertices for each occupied slot. Each slot may have its own topology |
| `faces_0`, `faces_1` | F × 3 per slot | Zero-based triangle indices with outward winding, fixed over the action |

Use slot 0 for the left hand and slot 1 for the right hand with human actions. For robot actions, each occupied slot contains one entire arm including its gripper. A single arm occupies slot 0. For two arms, preserve their ordering across the clip. Use the corresponding convention with the joint checkpoint. An entirely absent slot needs only its false presence mask. Align all 22 poses to the intended forecast times, starting at the observation.

Preparation resizes RGB and geometry to 576 × 320, normalizes the observed pointmap, samples 81,920 surface points per occupied slot and pose, and encodes them with TripoSG. The sampled surface identities are held fixed across the poses of each slot. Keep the resulting observation and surface archives together.

## Forecast from prepared inputs

Install with `python -m pip install .` when your surfaces are already encoded. In Python, load the predictor once and reuse it across clips.

```python
import numpy as np
from aftermath import Aftermath

predictor = Aftermath.from_pretrained("human")
with np.load("prepared/observation.npz") as scene, np.load("prepared/surfaces.npz") as action:
    tracks = predictor.predict(scene, action)  # float32, (22, N, 3)
```

The observation archive contains `rgb_obs` in [−1, 1] and normalized `pj_obs`, both shaped (3, 320, 576), plus `query_uv` in model-resolution pixels, `pj_mean` (3,) and a positive scalar `pj_scale`. The surface archive uses the same normalization and includes these fields.

| Array | Shape | Meaning |
| --- | --- | --- |
| `surface_latents` | 22 × 2 × 2048 × 64 | TripoSG posterior means |
| `surface_anchor_xyz` | 22 × 2 × 2048 × 3 | Token anchors in normalized scene coordinates |
| `surface_center`, `surface_scale` | 22 × 2 × 3 and 22 × 2 × 1 | Local box midpoint and positive scale (largest side divided by 1.96) |
| `surface_resample_indices` | 22 × 2 × 256 | Farthest-point anchor indices |
| `hand_present` | 22 × 2 | Boolean occupancy |
| `surface_hierarchy_indices` (optional) | 22 × 2 × 1024 | Nested anchor indices, with the 256 sampled anchors as their prefix |

The predictor reconstructs the hierarchy when the archive omits it. Include matching `w2c_lastobs` matrices in both archives if either carries a reference-camera transform. Use zero features and anchors and unit scale for absent slots.

Loading the predictor enables cuDNN autotuning and TF32 for the process and folds the fixed backbone offsets into the selected weights once. A forecast encodes the observation, runs one transformer pass and decodes displacement with the causal temporal decoder. The CLI writes `tracks` (22 × N × 3) in the original pointmap units and `query_uv` in model-resolution pixels, preserving query order. Frame zero contains the sampled observation. [Third-party components](THIRD_PARTY.md)

## License

The original Aftermath code and documentation are licensed under Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0). You may share and adapt them for noncommercial purposes with attribution. Third-party components and assets are governed by their respective licenses. [License text](LICENSE) · [Third-party notices](THIRD_PARTY.md)

Prepare training sets from recordings or existing teacher tracks using the [data preparation guide](DATA.md).
