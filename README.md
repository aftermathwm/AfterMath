# Aftermath

Aftermath predicts how 3D scene points will move given one RGB frame, its aligned XYZ pointmap, and a proposed human or robot action. Supply the action as 22 poses of a mesh, or reuse its encoded surface features. The output contains the observed position and 21 forecast positions for every query pixel.

## Run an example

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

## Supply a clip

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
