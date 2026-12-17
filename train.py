"""Fine-tune on patient-separated folders and evaluate the held-out ensemble."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from ml import SIZES, CLASSES, load_models, network, transform


def rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def dataset(folder, name, training=False):
    data = ImageFolder(folder, transform=transform(name, training), loader=rgb)
    if data.classes != CLASSES:
        raise ValueError(f'{folder} needs exactly {CLASSES} subfolders')
    return data


@torch.no_grad()
def predict(model, data, batch, device):
    model.eval()
    return torch.cat([model(x.to(device)).softmax(1)[:, 1].cpu()
                      for x, _ in DataLoader(data, batch_size=batch)]).numpy()


def fit(args, name, device):
    train = dataset(args.data / 'train', name, True)
    val = dataset(args.data / 'val', name)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, drop_last=len(train) % args.batch == 1)
    model = network(name, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best = -1
    for epoch in range(args.epochs):
        model.train()
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
        auc = roc_auc_score(val.targets, predict(model, val, args.batch, device))
        print(f'{name} epoch {epoch + 1}: validation ROC-AUC {auc:.4f}', flush=True)
        if auc > best:
            best = auc
            torch.save({'classes': CLASSES, 'architecture': name, 'state_dict': model.state_dict()},
                       args.out / f'{name}.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--out', type=Path, default=Path('weights'))
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--evaluate-only', action='store_true')
    args = parser.parse_args()
    if args.batch < 2 or args.epochs < 1:
        parser.error('batch must be >= 2 and epochs >= 1')
    args.out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if not args.evaluate_only:
        for name in SIZES:
            fit(args, name, device)
    probabilities = []
    for name, model in load_models(args.out).items():
        test = dataset(args.data / 'test', name)
        probabilities.append(predict(model.to(device), test, args.batch, device))
    scores = np.mean(probabilities, axis=0)
    labels = scores >= .5
    tn, fp, fn, tp = confusion_matrix(test.targets, labels, labels=[0, 1]).ravel().tolist()
    metrics = dict(images=len(test), threshold=.5, accuracy=accuracy_score(test.targets, labels),
                   roc_auc=roc_auc_score(test.targets, scores), tn=tn, fp=fp, fn=fn, tp=tp,
                   sensitivity=tp/(tp+fn), specificity=tn/(tn+fp))
    report = json.dumps(metrics, indent=2)
    (args.out / 'test_metrics.json').write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    main()
