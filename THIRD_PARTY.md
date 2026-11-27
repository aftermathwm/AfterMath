# Third-party components

The causal VAE and transformer primitives in `src/aftermath/vae.py` and `src/aftermath/backbone.py` adapt Wan2.1 and DiffSynth-Studio code for observation encoding, trajectory forecasting and displacement decoding. Both projects distribute this code under the Apache License 2.0. [Wan2.1](https://github.com/Wan-Video/Wan2.1), [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), [license text](licenses/Apache-2.0.txt).

The mesh encoder implements the TripoSG encoder architecture and reads the published VAE weights. See the original authors’ code, license and notices. [TripoSG](https://github.com/VAST-AI-Research/TripoSG), [license](licenses/TripoSG.txt), [notices](licenses/TripoSG-NOTICE.txt).

Model weights are distributed separately by their respective publishers. [Aftermath](https://huggingface.co/MichaelYe/aftermath), [TrackCraft3r](https://huggingface.co/trackcraft3r/checkpoint), [TripoSG](https://huggingface.co/VAST-AI/TripoSG).
