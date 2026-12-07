"""The harness: a plain CNN classifier that scores whether a generated image
looks like the word it was prompted with. Trained and checked on real data first.

Run:  python judge.py    (trains, reports real test accuracy, saves judge.pt)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import HERE, device, load


class Judge(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, 256), nn.ReLU(), nn.Linear(256, 10))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def accuracy(model, x, y, dev, bs=1000) -> float:
    model.eval()
    hits = sum((model(x[i:i + bs].to(dev)).argmax(1).cpu() == y[i:i + bs]).sum().item()
               for i in range(0, len(x), bs))
    return hits / len(x)


def load_judge(dev) -> Judge:
    j = Judge().to(dev)
    j.load_state_dict(torch.load(HERE / "judge.pt", map_location=dev))
    return j.eval()


def main(epochs: int = 6) -> None:
    torch.manual_seed(0)
    dev = device()
    xtr, ytr = load("train")
    xte, yte = load("test")
    model = Judge().to(dev)
    opt = torch.optim.AdamW(model.parameters(), 2e-3)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(model(xtr[idx].to(dev)), ytr[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"epoch {ep + 1}: real test accuracy {accuracy(model, xte, yte, dev):.4f}", flush=True)
    torch.save(model.state_dict(), HERE / "judge.pt")


if __name__ == "__main__":
    main()
