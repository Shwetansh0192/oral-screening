"""Model definitions and the shared training/serving image pipeline."""
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms as T

SIZES = {'b1': 240, 'b2': 260}
CLASSES = ['negative', 'positive']


def network(name, pretrained=False):
    constructor = {'b1': models.efficientnet_b1, 'b2': models.efficientnet_b2}[name]
    model = constructor(weights='DEFAULT' if pretrained else None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    return model


def transform(name, training=False):
    size = SIZES[name]
    ops = [T.Resize((size, size))]
    if training:
        ops.extend([T.RandomHorizontalFlip(), T.ColorJitter(brightness=.1, contrast=.1)])
    return T.Compose([*ops, T.ToTensor(), T.Normalize((.485, .456, .406), (.229, .224, .225))])


def load_models(folder):
    ensemble = {}
    for name in SIZES:
        checkpoint = torch.load(folder / f'{name}.pt', map_location='cpu', weights_only=True)
        if checkpoint['classes'] != CLASSES or checkpoint['architecture'] != name:
            raise ValueError(f'Unexpected class order or architecture: {name}')
        model = network(name)
        model.load_state_dict(checkpoint['state_dict'])
        ensemble[name] = model.eval().requires_grad_(False)
    return ensemble


def infer(ensemble, image):
    scores, maps = {}, []
    for name, model in ensemble.items():
        x = transform(name)(image).unsqueeze(0)
        features = model.features(x).requires_grad_()
        logits = model.classifier(model.avgpool(features).flatten(1))
        scores[name] = logits.softmax(1)[0, 1].item()
        # Positive-class Grad-CAM without mutable forward/backward hooks.
        grad, = torch.autograd.grad(logits[0, 1], features)
        cam = (grad.mean((2, 3), keepdim=True) * features.detach()).sum(1).relu()[0]
        cam = cam / cam.max().clamp_min(1e-12)
        maps.append(np.asarray(Image.fromarray(cam.numpy()).resize(image.size, Image.Resampling.BILINEAR)))
    return scores, np.mean(maps, axis=0)
