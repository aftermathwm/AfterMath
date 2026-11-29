# Third-party components

The causal VAE and transformer primitives in `src/aftermath/vae.py` and `src/aftermath/backbone.py` adapt Wan2.1 and DiffSynth-Studio code for observation encoding, trajectory forecasting and displacement decoding. Both projects distribute this code under the Apache License 2.0. [Wan2.1](https://github.com/Wan-Video/Wan2.1), [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), [license text](licenses/Apache-2.0.txt).

The mesh encoder implements the TripoSG encoder architecture and reads the published VAE weights. See the original authors’ code, license and notices. [TripoSG](https://github.com/VAST-AI-Research/TripoSG), [license](licenses/TripoSG.txt), [notices](licenses/TripoSG-NOTICE.txt).

Model weights are distributed separately by their respective publishers. [Aftermath](https://huggingface.co/MichaelYe/aftermath), [TrackCraft3r](https://huggingface.co/trackcraft3r/checkpoint), [TripoSG](https://huggingface.co/VAST-AI/TripoSG).

The video extra uses the chumpy-fix distribution to read Chumpy objects stored in licensed MANO files. [Package](https://pypi.org/project/chumpy-fix/0.0.1/), [upstream Chumpy](https://github.com/mattloper/chumpy).

RGB preprocessing uses upstream libraries and separately distributed weights for camera and depth reconstruction, hand detection, temporal MANO estimation, segmentation, and optical flow. HaWoR and MANO assets are installed by the user under their respective terms. [VGGT-Ω](https://github.com/facebookresearch/vggt-omega), [WiLoR](https://github.com/rolpotamias/WiLoR), [HaWoR](https://github.com/ThunderVVV/HaWoR), [MANO](https://mano.is.tue.mpg.de/license.html), [SAM 3](https://huggingface.co/facebook/sam3), [TorchVision RAFT](https://github.com/pytorch/vision/tree/main/torchvision/models/optical_flow).

Raw recording preparation uses TrackEverything for teacher trajectories and visibility. Install the upstream tracker and obtain its published weights. [TrackEverything](https://trackeverything.github.io/)
