# Prepare training data

Install the package with the mesh extra in your accelerator environment. For Trainium, follow the [native runtime and CPU teacher setup](TRAINIUM.md#data-preparation). The packager writes the observation, action surface features and trajectory targets consumed by the trainer. Each split gets a portable JSON manifest with paths relative to the dataset directory.

```sh
python -m pip install '.[mesh]'
aftermath-prepare-data sources.json --output-dir dataset
```

Use unique clip IDs across splits. Source paths are relative to the source manifest. Run into a new output directory. The command checks frame alignment and label shapes, then loads every packed clip through the training reader before publishing the dataset.

## Existing teacher tracks and posed meshes

```json
[
  {"id":"reach_01","domain":"human","split":"train","clip":"reach/input.npz","teacher":"reach/teacher.npz"},
  {"id":"lift_03","domain":"robot","split":"val","clip":"lift/input.npz","teacher":"lift/teacher.npz"}
]
```

The clip archive contains first-frame `rgb` (uint8 H × W × 3), `xyz` (float H × W × 3), `query_uv` (N × 2 original-image xy pixels), `source_frame_indices` (22 distinct ordered integers), and `hand_present` (boolean 22 × 2). Each occupied slot i has `vertices_i` (22 × V × 3) and `faces_i` (F × 3). Observation, meshes, and teacher XYZ must share units and the fixed first-camera coordinate system.

The teacher archive contains `tracks` (22 × N × 3), `visibility` (22 × N probabilities), `query_region` (N integers, background 0, object 1, actor 2), `actor_excluded` (N booleans), and the same `query_uv` and `source_frame_indices` as the clip. The packager maps pixel coordinates to the model grid once and encodes the supplied posed meshes. Training uses 2,048 surface samples per occupied pose by default.

## Raw recordings

Install the video extra, the TrackEverything package exposing `trackeverything.demo_hf.TrackEverything`, and its checkpoint. Use `--tracker-python` to run TrackEverything in a separate environment. When using the upstream checkout, name it `trackeverything` and put its parent on `PYTHONPATH` in the tracker environment. Use the [tested TrackEverything revision and installation instructions](https://github.com/ayushjain1144/trackeverything/tree/04fbd0c90b75d6e316df8786facf76a3816428e1#installation) with the [TrackEverything weights](https://huggingface.co/katefgroup/TrackEverything). For human videos, set up the HaWoR repository, its licensed MANO assets and its Python environment as described in the inference guide. Supply a first-frame region map as an H × W integer NPY at the original video resolution, or use SAM 3 prompts as shown below. It labels background, object and actor with the same values as the teacher archive. The video must contain enough distinct frames for the 22-step forecast.

```json
[
  {"id":"human_drawer","domain":"human","split":"train","video":"drawer.mp4","regions":"drawer_regions.npy"},
  {"id":"robot_pick","domain":"robot","split":"val","video":"pick.mp4","regions":"pick_regions.npy","camera":"pick_camera.npz","robot":"pick_links.npz"}
]
```

```sh
python -m pip install '.[video,mesh]'
aftermath-prepare-data recordings.json --output-dir dataset \
  --hawor-root /opt/HaWoR --hand-python /opt/hawor-env/bin/python \
  --tracker-weights /models/TrackEverything/model.pth
```

To generate the region map from the recording, replace the `regions` field with `"object_prompts":["frying pan"]`, using names for the objects in the first selected frame. The default actor prompts are `hand` for humans, and `robot arm` and `gripper` for robots. Override them with a nonempty `actor_prompts` list if needed. SAM 3 combines all object detections, assigns overlapping actor pixels to the actor class, and writes the full-resolution `regions.npy` under the output clip ID for inspection. If the segmentation misses a target or selects the wrong instance, use a corrected region map. The command reports an error if no object pixels survive actor exclusion.

Use `--teacher-device cpu` to run the camera, hand fitting and tracking stages on host CPUs. The tracker interpreter must have a matching CPU implementation of its PyTorch extensions.

The recording path samples 22 frames by presentation time, estimates a separate frame-zero pointmap, fits the hand sequence, and tracks first-frame queries with TrackEverything. Its labels and meshes are registered to the observed camera. Video processing accepts local depth, segmentation, optical-flow and surface-encoder weights. Use `--help` for the corresponding flags.

For calibrated recordings, supply a camera NPZ with `depth` (22 × H × W), `intrinsics` (22 × 3 × 3), `extrinsics_w2c` (22 × 4 × 4), and `source_frame_indices` for the actual sampled frames. Intrinsics must match the depth resolution. The fixed first-camera coordinate system is right-handed with positive depth along z. A robot recording requires calibration and a registered robot action. Its NPZ accepts the posed mesh format above or `link_vertices` (V × 3 link-local positions), `vertex_link` (V integer link IDs), `faces` (F × 3), `link_to_camera0` (22 × L × 4 × 4 recorded forward kinematics), and `source_frame_indices`. Link translations, vertices and calibrated depth use the same units. Provide a common image crop and lens correction across RGB and depth.

Use `--extract-only` to save registered observations, meshes, teacher tracks and a new `sources.json` before encoding. Copy this directory between machines, then run the same packager on its `sources.json` to build the training dataset.

## Paper training and validation splits

The [clip index](src/aftermath/training/paper_splits.tsv.gz) lists 51,510 training clips and 2,862 validation clips. Each tab-separated row contains the clip ID, split, human or robot domain, dataset name, source recording ID, and 22 zero-based frame indices in that source sequence. The index is included in the installed wheel.

| Source | Domain | Train clips | Validation clips |
| --- | --- | ---: | ---: |
| [Action100M](https://github.com/facebookresearch/Action100M) | Human | 3,063 | 0 |
| [GigaHands](https://github.com/brown-ivl/GigaHands) | Human | 2,899 | 482 |
| [OakInk](https://github.com/oakink/OakInk/blob/main/docs/datasets.md) | Human | 1,217 | 126 |
| [Something-Something V2](https://www.qualcomm.com/developer/software/something-something-v-2-dataset) | Human | 9,767 | 526 |
| [ABC](https://abc-robot-dataset.github.io/) | Robot | 2,656 | 50 |
| [BridgeData V2](https://bridgedata-v2.github.io/) | Robot | 6,439 | 342 |
| [DROID](https://github.com/droid-dataset/droid/blob/main/docs/the-droid-dataset.md) | Robot | 6,368 | 359 |
| [RoboMIND](https://x-humanoid-robomind.github.io/) | Robot | 17,675 | 951 |
| [T-Rex](https://tactile-reactive-dexterous.github.io/) | Robot | 1,426 | 26 |

Obtain the recordings and any calibration or kinematics from the respective providers. Match each local input to its clip ID. A source recording ID identifies the sequence used for annotation. When using an uncut master video, account for the curated sequence's start frame, frame rate and camera view before applying its frame indices. Recreating the exact teacher labels also requires the corresponding camera geometry, region annotations and poses. The split index contains identification and timing metadata.

With media or extracted bundles available locally, supply the IDs and file paths in a source manifest. For example, a row for Something-Something V2 can contain `{"id":"ssv2_100053","clip":"100053/clip.npz","teacher":"100053/teacher.npz"}`. Prepare a complete collection or a subset with the same command.

```sh
aftermath-prepare-data local-sources.json --paper-splits --output-dir dataset
```

The packager looks up the split, domain and frame indices, rejects conflicting metadata and checks the supplied bundles' frames. For raw video it decodes the indexed frames directly. Supply the region mask and robot calibration in the coordinates of the first selected frame. Use `--device neuron` on the Trainium branch.
