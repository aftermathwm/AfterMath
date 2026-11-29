# AfterMath on Trainium

Use a Trainium2 or Trainium3 host with the native TorchNeuron runtime, BF16 PyTorch, and the Neuron compiler on PATH. Install AfterMath in that environment. Use the full `torch-neuronx` native backend for both training and inference. See the [AWS TorchNeuron installation guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/torch/index.html).

## Inference

```sh
python -m pip install .
aftermath --device neuron --variant joint \
  --observation sample/observation.npz --surfaces sample/surfaces.npz \
  --checkpoint weights/checkpoint_joint.safetensors --base weights/model.safetensors \
  --output tracks.npz
```

For a rendered forecast on a standalone Trainium host, pass `--device neuron` to `aftermath-run --frame ... --hands ...` with frame-aligned XYZ and intrinsics. For RGB video, the host CPU runs the camera and hand models. Replay bundles already include the geometry.

The checkpoint and prepared inputs have the same schema on both devices. The output contains 22 frames of XYZ coordinates and the corresponding first-frame query pixels.

## Data preparation

```sh
python -m pip install '.[mesh]'
aftermath-prepare-data sources.json --device neuron --mesh-weights weights/triposg.safetensors --output-dir dataset
```

The surface encoder runs on Trainium. For recordings, install the video extra and the upstream tracker and hand-model environments described in the [data preparation guide](DATA.md). On a Trainium host, `--device neuron` defaults to CPU for camera reconstruction, hand fitting and teacher tracking. This also accepts calibrated robot videos and recorded link poses.

```sh
aftermath-prepare-data recordings.json --device neuron --teacher-device cpu \
  --hawor-root /opt/HaWoR --hand-python /opt/hawor-env/bin/python \
  --tracker-python /opt/tracker-env/bin/python --tracker-weights /models/TrackEverything/model.pth \
  --mesh-weights weights/triposg.safetensors --output-dir dataset
```

If a GPU is available for the teacher models, run `aftermath-prepare-data recordings.json --extract-only --output-dir extracted` there. Transfer the extracted directory and pass its `sources.json` to the Trainium packager. The trainer also accepts fully packed GPU datasets.

## Training

Run one process per selected logical NeuronCore. Training recomputes causal decoder frames and keeps the saved tensors for backward in host RAM. Allocate host memory for every local rank and leave space for the optimizer checkpoint. This example uses four cores and a shared checkpoint directory.

```sh
torchrun --standalone --nproc-per-node=4 -m aftermath.training.train \
  --device neuron --variant human --train dataset/train.json --val dataset/val.json \
  --base weights/model.safetensors --output outputs/human
```

For multinode runs use the same node-rank and rendezvous options as in [training](TRAINING.md). Configure the Neuron collective runtime for your cluster. Each rank needs a distinct logical core. If your scheduler sets `NEURON_RT_VISIBLE_CORES`, supply the node-local list or range allocated to the torchrun job. Use a topology supported by the collective runtime, with the same number of logical cores on each participating chip. On a Trn2.48xlarge in the default LNC2 configuration, cores 0–7 span two complete chips. FSDP2 shards parameters within a group of up to four ranks and replicates across groups. Trainable weights use FP32 optimizer state and BF16 compute. Supply `--resume outputs/human/epoch-001` to restore the epoch and AdamW state with the same training manifest and schedule. Each completed epoch directory contains an inference Safetensors export and a native training checkpoint. The full checkpoint export requires host RAM and shared storage for the model and optimizer.
