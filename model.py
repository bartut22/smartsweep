"""A small ensemble of masked-curve reconstruction networks."""
import numpy as np
import torch
from torch import nn
from scipy.signal import find_peaks


def peak_indices(curve):
    # Operational definition, not an RF compliance standard.
    return find_peaks(curve, prominence=.08)[0]


def peak_targets(curves):
    labels = np.zeros_like(curves)
    radius = max(1, round(.005*curves.shape[1]))
    for label, curve in zip(labels, curves):
        for p in peak_indices(curve):
            label[max(0, p-radius):p+radius+1] = 1
    return labels


def interpolate(values, mask):
    """Straight lines between observed points, using only visible values."""
    x = np.arange(values.shape[1])
    m = np.asarray(mask, dtype=bool)
    return np.stack([np.interp(x, x[row], y[row]) for y, row in zip(values, m)]).astype(np.float32)


def distance(mask):
    """Distance to closest measured grid index, as a fraction of the band."""
    mask = np.asarray(mask, dtype=bool)
    x = np.arange(mask.shape[1])
    left = np.maximum.accumulate(np.where(mask, x, -len(x)), axis=1)
    right = np.minimum.accumulate(np.where(mask, x, 2*len(x))[:, ::-1], axis=1)[:, ::-1]
    return (np.minimum(x-left, right-x)/(len(x)-1)).astype(np.float32)


class CurveNet(nn.Module):
    def __init__(self, points):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(2*points, 128), nn.ReLU(),
                                    nn.Linear(128, 128), nn.ReLU(),
                                    nn.Linear(128, 2*points))

    def forward(self, values, mask):
        # The baseline is already good in densely measured regions.
        baseline = torch.from_numpy(interpolate(values.numpy(), mask.numpy()))
        gate = torch.from_numpy(np.minimum(1, 10*distance(mask.numpy())))
        raw = self.layers(torch.cat((baseline, mask), dim=-1))
        correction, logits = raw.chunk(2, dim=-1)
        return baseline + gate*correction, logits


def random_masks(batch, points, rng, max_budget=65):
    masks = np.zeros((batch, points), dtype=np.float32)
    for row in masks:
        k = rng.integers(5, min(max_budget, points)+1)
        if rng.random() < .3:
            row[np.linspace(0, points-1, k, dtype=int)] = 1
        else:
            row[[0, -1]] = 1
            row[rng.choice(np.arange(1, points-1), k-2, replace=False)] = 1
    return torch.from_numpy(masks)


def loss_for(model, y, labels, mask):
    prediction, logits = model(y*mask, mask)
    unseen = 1-mask
    weights = 1+4*labels
    mse = ((prediction-y).square()*unseen*weights).sum()/unseen.sum().clamp_min(1)
    bce = nn.functional.binary_cross_entropy_with_logits(logits, labels)
    return mse + .1*bce


def fit_ensemble(train, val, epochs=20, members=3, seed=42, max_budget=65):
    train, val = torch.from_numpy(train), torch.from_numpy(val)
    train_peaks = torch.from_numpy(peak_targets(train.numpy()))
    val_peaks = torch.from_numpy(peak_targets(val.numpy()))
    points = train.shape[1]
    val_mask = random_masks(len(val), points, np.random.default_rng(seed), max_budget)
    models = []
    for member in range(members):
        torch.manual_seed(seed+member)
        rng = np.random.default_rng(seed+member)
        model = CurveNet(points)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        best, state = float('inf'), None
        for epoch in range(epochs):
            model.train()
            order = rng.permutation(len(train))
            for start in range(0, len(order), 64):
                idx = order[start:start+64]
                mask = random_masks(len(idx), points, rng, max_budget)
                loss = loss_for(model, train[idx], train_peaks[idx], mask)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                score = loss_for(model, val, val_peaks, val_mask).item()
            if score < best:
                best = score
                state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state)
        models.append(model.eval())
        print(f'Model {member+1}/{members}: best validation loss {best:.5f}')
    return models


@torch.no_grad()
def predict(models, values, mask):
    v = torch.as_tensor(values, dtype=torch.float32)
    m = torch.as_tensor(mask, dtype=torch.float32)
    outputs = [model(v, m) for model in models]
    curves = torch.stack([a.clamp_min(0) for a, _ in outputs])
    risk = torch.stack([b.sigmoid() for _, b in outputs]).mean(0).numpy()
    mean, variance = curves.mean(0).numpy(), curves.var(0, unbiased=False).numpy()
    mean = np.where(mask, values, mean)  # preserve actual measurements
    return mean, variance, risk
