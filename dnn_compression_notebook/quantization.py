"""Differentiable squared-distance vector quantization (student exercise)."""
import torch


def soft_quantize(flat, codebook, temperature):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    distances = (flat.square().sum(dim=1, keepdim=True)
                 + codebook.square().sum(dim=1).unsqueeze(0)
                 - 2 * flat @ codebook.T)
    probabilities = torch.softmax(-distances / temperature, dim=-1)
    return probabilities @ codebook, probabilities
