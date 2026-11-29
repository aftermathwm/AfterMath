"""Image evidence used to refine the native hand fit."""

import cv2
import numpy as np
import torch


@torch.inference_mode()
def sam_masks(requests, sam_weights, device):
    """Return a source-resolution union of the SAM instances for each image and prompt."""
    from transformers import Sam3Model, Sam3Processor

    source = str(sam_weights or "facebook/sam3")
    options = (
        {} if sam_weights else {"revision": "3c879f39826c281e95690f02c7821c4de09afae7"}
    )
    model = Sam3Model.from_pretrained(source, **options).to(device).eval()
    processor = Sam3Processor.from_pretrained(source, **options)
    masks = []
    for image, prompt in requests:
        inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
        result = processor.post_process_instance_segmentation(
            model(**inputs),
            threshold=0.25,
            mask_threshold=0.5,
            target_sizes=inputs["original_sizes"].tolist(),
        )[0]
        raw = result["masks"].detach().cpu().numpy().reshape(-1, *image.shape[:2])
        masks.append(raw.any(0))
    return masks


@torch.inference_mode()
def masks_and_flow(images, sam_weights, flow_weights, device):
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    masks = [
        cv2.resize(mask.astype(np.uint8), (576, 320), interpolation=cv2.INTER_NEAREST)
        > 0
        for mask in sam_masks(
            ((image, "hand") for image in images), sam_weights, device
        )
    ]
    net = raft_small(weights=None if flow_weights else Raft_Small_Weights.C_T_V2)
    if flow_weights:
        net.load_state_dict(
            torch.load(flow_weights, map_location="cpu", weights_only=True)
        )
    net.eval().to(device)
    frames = (
        torch.from_numpy(np.stack([cv2.resize(im, (576, 320)) for im in images]))
        .to(device)
        .permute(0, 3, 1, 2)
        .float()
        / 127.5
        - 1
    )
    yy, xx = np.mgrid[:320, :576]
    grid = np.stack((xx, yy), -1).astype(np.float32)
    forward, valid = [], []
    for t in range(len(images) - 1):
        pair = frames[t : t + 2]
        f, b = (
            net(pair, pair.flip(0), num_flow_updates=12)[-1]
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
        end = grid + f
        back = cv2.remap(b, end, None, cv2.INTER_LINEAR)
        inside = (end >= [1, 1]).all(-1) & (end < [575, 319]).all(-1)
        valid.append(
            inside
            & (
                np.linalg.norm(f + back, axis=-1)
                < 1.5 + 0.05 * np.linalg.norm(f, axis=-1)
            )
        )
        forward.append(f)
    return np.stack(masks), {"forward": np.stack(forward), "valid": np.stack(valid)}
