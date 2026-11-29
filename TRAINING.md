# GPU training

Aftermath learns displacement, velocity, and acceleration from 22-frame teacher trajectories. The model observes the first RGB frame, its pointmap, and the proposed sequence of hand or robot meshes. The frozen encoders produce scene and action features. The trainable modules are the TrackCraft3R backbone, surface-action adapter, trajectory refinement and projection heads, and three causal VAE decoders. The decoders start from independent copies of the same pretrained weights.

## Run

Install CUDA-enabled PyTorch on each training node, then run `python -m pip install .` from the repository root. Use BF16-capable GPUs and a shared filesystem for the manifests, clip archives, and checkpoint directory. Each rank loads the pinned TrackCraft3R checkpoint. For offline use, pass `--base weights/model.safetensors`.

On one node with eight GPUs, run

```sh
torchrun --standalone --nproc-per-node=8 -m aftermath.training.train \
  --variant human --train data/train.json --val data/val.json --output outputs/human
```

For two eight-GPU nodes, run the following on each node. Set `NODE_RANK` to 0 or 1, and set `MASTER_ADDR` to the address of the first node.

```sh
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29500 -m aftermath.training.train \
  --variant joint --train data/train.json --val data/val.json --output outputs/joint
```

Each GPU processes one clip per microbatch. FSDP shards the trainable parameters, and gradient accumulation gives the effective global batch below. The number of GPUs must divide the global batch. The sampler shuffles clips each epoch and pads the final distributed shard as needed. The final optimizer update of an epoch can be smaller. Joint training shuffles the pooled human and robot clips in their natural proportions.

| Preset | Global batch | Peak backbone LR | Warmup updates |
| --- | ---: | ---: | ---: |
| Human | 64 | 5.00 × 10⁻⁵ | 100 |
| Robot | 128 | 7.07 × 10⁻⁵ | 50 |
| Joint | 128 | 7.07 × 10⁻⁵ | 50 |

The default schedule is 30 epochs. To use the paper training schedules, pass `--epochs 30` for human or `--epochs 20` for robot and joint training. Use the [paper clip index and preparation instructions](DATA.md#paper-training-and-validation-splits) to reproduce the split membership. Set `--epochs` before starting to choose a different duration. The optimizer is AdamW with weight decay 0.01 and global gradient-norm clipping at 1.0. Peak learning rates for the temporal decoders, prediction heads, and action adapter are 2×, 4×, and 8× the backbone rate. Linear warmup is followed by cosine decay. The backbone, head and adapter use an absolute floor of one tenth of the peak backbone rate. The decoder floor is twice the backbone floor.

## Prepare clips

Each manifest is a JSON list. Paths are relative to that manifest. Use a unique clip ID and a domain of `human` or `robot`. Use disjoint clip IDs for the training and validation manifests.

```json
[
  {
    "id": "example_clip",
    "domain": "human",
    "observation": "example_clip/observation.npz",
    "surfaces": "example_clip/surfaces.npz",
    "targets": "example_clip/targets.npz"
  }
]
```

Use the observation and surface archive formats described in the [inference guide](README.md#prepare-an-rgbxyz-scene-and-posed-meshes). To prepare a frame, pointmap and posed meshes with the paper's 2,048 sampled surface locations per pose, run the following after installing the mesh extra.

```sh
python -m pip install '.[mesh]'
aftermath-prepare example_clip.npz --surface-points 2048 --output-dir data/example_clip
```

The trainer accepts 2,048 encoded surface anchors per occupied slot and frame. The action adapter reduces these to 1,024, 512, and then 256 tokens. Each target archive must come from the corresponding teacher annotation and contain the following NumPy arrays.

| Field | Shape | Convention |
| --- | --- | --- |
| `tracks` | (22, N, 3) | Float XYZ in the fixed first-camera frame, in the same units as the **unnormalized** observation pointmap. Missing coordinates may be NaN. |
| `query_uv` | (N, 2) | Frame-zero (x, y) pixel coordinates on the 576 × 320 model grid, in the same order as the tracks. |
| `visibility` | (22, N) | Teacher visibility in [0, 1]. Zero marks a missing observation. |
| `query_region` | (N,) | First-frame region labels. Background = 0, object = 1, hand or robot = 2. |
| `actor_excluded` | (N,) | Boolean mask of hand or robot points to exclude from supervision. |
| `source_frame_indices` | (22,) | Strictly increasing source indices, including the observation. Relative intervals are preserved when rescaling to [0, 21]. |

Up to 2,048 object and 5,000 background queries are sampled per clip without replacement from visible first-frame anchors. The selection is fixed by clip ID. Each trajectory uses the observation's normalization. Velocity uses consecutive time intervals and acceleration uses the interval between velocity midpoints. The motion weight is `sigmoid(5 × (step_distance / 0.003 − 1))`. Pair and triple visibility masks control which targets contribute. Each of the five loss terms pools its weighted squared error over the whole optimizer update, including ranks and accumulation steps. The objective is `10 × (D + V + A + 0.1 × (V_consistency + A_consistency))`. Each term uses its corresponding displacement, velocity, or acceleration scale.

## Validation and checkpoints

The distributed human checkpoint scores 0.500 DQS on OOD Human. The paper’s main OOD Human comparison uses a separate human checkpoint. The [pinned model card](https://huggingface.co/MichaelYe/aftermath/blob/02e0ee35775a8c3c2857344c0e3c9183ebe228f9/README.md#training-and-evaluation) reports the scores for all three distributed checkpoints.

With `--val`, each epoch reports held-out loss, object ADE and FDE, MoveF1, MoveIoU, TVO, VVO, and DQS. Object distances are in reconstruction units. Motion overlap and DQS use eligible clips with at least five moving object points. A metric with no eligible clips is reported as NaN.

A completed checkpoint directory contains `resume/` with sharded model and AdamW state, `state.json` with the schedule position, and `checkpoint_human.safetensors`, `checkpoint_robot.safetensors`, or `checkpoint_joint.safetensors` for inference. Use `--save-every N` to select the checkpoint interval. The final epoch is always saved.

To continue, use the original training manifest, base weights, variant, and epoch schedule, and add `--resume outputs/human/epoch-005` to the training command. To forecast, pass the exported Safetensors file to the matching inference variant.

```sh
aftermath-run --variant human --frame frame.png --hands hands.npz \
  --checkpoint outputs/human/epoch-005/checkpoint_human.safetensors --output-dir outputs/prediction
```

Prepare training sets from recordings or existing teacher tracks using the [data preparation guide](DATA.md).
