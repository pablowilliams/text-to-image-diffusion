"""Score prompt adherence: generate 100 images per word and ask the judge what it sees.

Also writes the figures: one row per word, and noise -> image progression.

Run after training:  python evaluate.py
"""
from __future__ import annotations

import json

import torch
from PIL import Image

from common import CLASSES, HERE, device, load
from diffusion import load_model, sample, to_grid
from judge import accuracy as judge_accuracy, load_judge

PER_CLASS = 100


@torch.no_grad()
def adherence(judge, imgs, labels) -> float:
    return (judge(imgs.to(labels.device)).argmax(1) == labels).float().mean().item()


def main() -> None:
    dev = device()
    model, judge = load_model(dev), load_judge(dev)
    labels = torch.arange(10, device=dev).repeat_interleave(PER_CLASS)
    noise = torch.randn(len(labels), 1, 28, 28).clamp(-1, 1)
    xr, yr = load("test")
    results = {"judge_real_test_accuracy": judge_accuracy(judge.eval(), xr, yr, dev),
               "baseline_pure_noise": adherence(judge, noise, labels)}
    print(f"pure noise (sanity floor, ~0.10 expected): {results['baseline_pure_noise']:.3f}")
    per_class = {}
    for w in (0.0, 1.0, 3.0):
        imgs = torch.cat([sample(model, labels[i:i + 500], w, seed=i)[0] for i in range(0, len(labels), 500)])
        results[f"guidance_w{w:g}"] = adherence(judge, imgs, labels)
        preds = judge(imgs.to(dev)).argmax(1)
        per_class[f"w{w:g}"] = {c: (preds[labels == k] == k).float().mean().item() for k, c in enumerate(CLASSES)}
        print(f"guidance w={w:g}: judge agrees with prompt on {results[f'guidance_w{w:g}']:.3f} of {len(labels)} images", flush=True)
    results["per_class"] = per_class
    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    grid_labels = torch.arange(10, device=dev).repeat_interleave(10)
    imgs, _ = sample(model, grid_labels, 3.0, seed=123)
    to_grid(imgs, 10).resize((10 * 30 * 3,) * 2, Image.NEAREST).save(HERE / "grid_all_words.png")
    # Noise -> image: one sample per word, frames every 40 steps (columns), words as rows.
    _, frames = sample(model, torch.arange(10, device=dev), 3.0, seed=7, keep_every=40)
    prog = torch.stack(frames, 1).reshape(-1, 1, 28, 28)
    to_grid(prog, len(frames)).resize((len(frames) * 90, 10 * 90), Image.NEAREST).save(HERE / "noise_to_image.png")
    print("wrote results.json, grid_all_words.png, noise_to_image.png")


if __name__ == "__main__":
    main()
