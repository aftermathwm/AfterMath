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

For a rendered forecast, install `.[review]` in the native environment. An image and a posed-mesh bundle with aligned geometry can run directly on Trainium.

Forecasting compiles each backbone block once and runs attention with the NKI flash-attention kernel. The first forecast in a fresh environment spends about three minutes compiling. A new process reuses the cached graphs and starts in under a minute, and later forecasts run at full speed. A forecast occupies one logical NeuronCore. To forecast several clips at once on one host, start one process per core and give each a distinct `NEURON_RT_VISIBLE_CORES`. Use the default LNC2 layout, because the full-length attention does not fit the memory of an LNC1 core.

For raw video or estimated depth, use a separate CPU video environment. VGGT-Ω requires NumPy 1.x, while native TorchNeuron on Python 3.12 requires NumPy 2.x. From the Trainium checkout, with the native environment active, run

```sh
python -m pip install '.[review]'
python -m venv .venv-video
.venv-video/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0 torchvision==0.29.0
.venv-video/bin/python -m pip install '.[video]'
```

Set up the [hand-model assets](README.md#one-time-setup) and authenticate for the required weights. From the native environment, run

```sh
aftermath-run --device neuron --video demo.mp4 --variant human \
  --preprocess-python "$PWD/.venv-video/bin/python" --hawor-root "$PWD/weights/HaWoR" \
  --output-dir outputs/demo
```

The CPU worker estimates the cameras and hands. The native environment encodes the meshes, predicts the tracks and renders the original recording alongside the forecast. The same interpreter option handles monocular depth when supplying a frame and mesh-only bundle.

The checkpoint and prepared inputs have the same schema on both devices. The output contains 22 frames of XYZ coordinates and the corresponding first-frame query pixels.

## Data preparation

```sh
python -m pip install '.[mesh]'
aftermath-prepare-data sources.json --device neuron --mesh-weights weights/triposg.safetensors --output-dir dataset
```

The surface encoder runs on Trainium. For raw recordings, use the CPU video environment for the teacher stage. Install TrackEverything in a CPU-compatible environment following the [data preparation guide](DATA.md). Supply its Python interpreter, with the upstream package importable there. The following commands accept recorded human hands or calibrated robot actions.

```sh
.venv-video/bin/aftermath-prepare-data recordings.json --extract-only --teacher-device cpu \
  --hawor-root "$PWD/weights/HaWoR" --tracker-python /opt/tracker-env/bin/python \
  --tracker-weights /models/TrackEverything/model.pth --output-dir extracted
aftermath-prepare-data extracted/sources.json --device neuron \
  --mesh-weights weights/triposg.safetensors --output-dir dataset
```

Use `--paper-splits` on the first command for indexed recordings. The extracted sources record their assigned domains, splits and selected frames.

If a GPU is available for the teacher models, run `aftermath-prepare-data recordings.json --extract-only --output-dir extracted` there. Transfer the extracted directory and pass its `sources.json` to the Trainium packager. The trainer also accepts fully packed GPU datasets.

## Training

Run one process per selected logical NeuronCore. Training recomputes causal decoder frames. During backpropagation, host RAM holds saved activations and the local AdamW moment shards. Each rank restores its shards before the accelerator optimizer update. Allocate host memory for every local rank and leave space for the optimizer checkpoint. This example uses four cores and a shared checkpoint directory.

```sh
torchrun --standalone --nproc-per-node=4 -m aftermath.training.train \
  --device neuron --variant human --train dataset/train.json --val dataset/val.json \
  --base weights/model.safetensors --output outputs/human
```

For multinode runs use the same node-rank and rendezvous options as in [training](TRAINING.md). Configure the Neuron collective runtime for your cluster. Each rank needs a distinct logical core. If your scheduler sets `NEURON_RT_VISIBLE_CORES`, supply the node-local list or range allocated to the torchrun job. Use a topology supported by the collective runtime, with the same number of logical cores on each participating chip. On a Trn2.48xlarge in the default LNC2 configuration, cores 0–7 span two complete chips. FSDP2 shards parameters within a group of up to four ranks and replicates across groups. Trainable weights use FP32 optimizer state and BF16 compute. Supply `--resume outputs/human/epoch-001` to restore the epoch and AdamW state with the same training manifest and schedule. Each completed epoch directory contains an inference Safetensors export and a native training checkpoint. The full checkpoint export requires host RAM and shared storage for the model and optimizer.
