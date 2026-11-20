"""Completed restoration exercises, shared by notebook and verification runner."""
import torch
import torch.nn.functional as F


def criterion(pred, target):
    return F.l1_loss(pred, target)


def train_one_batch(model, degraded, clean, criterion, optimizer, scaler, device):
    model.train()
    degraded = degraded.to(device, non_blocking=True)
    clean = clean.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        restored = model(degraded)
        loss = criterion(restored, clean)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return float(loss.detach().item())
