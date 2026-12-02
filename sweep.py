"""Compare equal-budget virtual VNA sweeps; save metrics and plots."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import toy, split
from model import fit_ensemble, predict, peak_indices, interpolate, distance


class Instrument:
    """One device per row. measure() reveals only requested frequencies."""
    def __init__(self, curves):
        self._truth = curves
        self.values = np.zeros_like(curves)
        self.mask = np.zeros_like(curves, dtype=bool)

    def measure(self, indices):
        rows = np.arange(len(self.values))
        indices = np.asarray(indices)
        if indices.shape != rows.shape or np.any(indices < 0) or np.any(indices >= self.values.shape[1]):
            raise ValueError('Supply one valid index per device')
        if self.mask[rows, indices].any():
            raise ValueError('Repeated measurement')
        self.values[rows, indices] = self._truth[rows, indices]
        self.mask[rows, indices] = True


def slope_next(values, mask):
    """Bisect intervals with large endpoint changes or large gaps."""
    choices = []
    for y, m in zip(values, mask):
        idx = np.flatnonzero(m)
        widths = np.diff(idx)
        scores = np.abs(np.diff(y[idx])) + widths/(len(y)-1)
        scores[widths < 2] = -np.inf
        j = scores.argmax()
        choices.append((idx[j]+idx[j+1])//2)
    return np.array(choices)


def smart_next(models, values, mask, step):
    gap = distance(mask)
    if step % 4 == 0:  # explore regardless of model confidence
        return gap.argmax(axis=1)
    _, variance, risk = predict(models, values, mask)
    std = np.sqrt(variance)
    std = np.where(mask, 0, std)
    std = std/(std.max(axis=1, keepdims=True)+1e-8)
    gap = gap/(gap.max(axis=1, keepdims=True)+1e-8)
    score = .5*std + .3*risk*gap + .2*gap
    return np.where(mask, -np.inf, score).argmax(axis=1)


def pca_fit(train, rank=16):
    center = train.mean(axis=0)
    _, _, basis = torch.pca_lowrank(torch.from_numpy(train-center), q=min(rank, *train.shape), center=False)
    return center, basis.numpy()


def pca_predict(pca, values, mask):
    center, basis = pca
    out = []
    for y, m in zip(values, mask):
        a = basis[m]
        # Ridge least squares: stabilizes underdetermined reconstruction.
        c = np.linalg.solve(a.T@a + .001*np.eye(a.shape[1]), a.T@(y[m]-center[m]))
        out.append(np.maximum(0, center+basis@c))
    return np.where(mask, values, out)


def run(curves, budget, method, models=None, pca=None):
    instrument = Instrument(curves)
    n, points = curves.shape
    if not 5 <= budget <= points:
        raise ValueError('Budget must be between 5 and grid length')
    fixed = np.linspace(0, points-1, budget, dtype=int)
    initial = np.linspace(0, points-1, 5, dtype=int)
    adaptive = method in ('slope', 'smart')
    for step in range(budget):
        if not adaptive or step < 5:
            choice = np.full(n, (initial if adaptive else fixed)[step])
        elif method == 'slope':
            choice = slope_next(instrument.values, instrument.mask)
        else:
            choice = smart_next(models, instrument.values, instrument.mask, step)
        instrument.measure(choice)
    v, m = instrument.values, instrument.mask
    if method in ('smart', 'neural-uniform'):
        estimate, _, _ = predict(models, v, m)
    elif method == 'pca':
        estimate = pca_predict(pca, v, m)
    else:
        estimate = interpolate(v, m)
    return estimate, m


def metrics(truth, estimate, mask):
    error = np.abs(truth-estimate)
    total = detected = sampled = predicted = 0
    radius = max(1, round(.005*truth.shape[1]))
    for y, pred, m in zip(truth, estimate, mask):
        peaks, guesses = peak_indices(y), peak_indices(pred)
        total += len(peaks)
        predicted += len(guesses)
        # One-to-one matching: do not count one prediction as multiple peaks.
        available = set(guesses.tolist())
        for p in peaks:
            if available:
                closest = min(available, key=lambda g: (abs(g-p), g))
                if abs(closest-p) <= radius:
                    detected += 1
                    available.remove(closest)
            sampled += int(m[max(0, p-radius):p+radius+1].any())
    return dict(rmse=float(np.sqrt(np.mean(error**2))),
                mean_max_error=float(error.max(axis=1).mean()),
                p95_max_error=float(np.quantile(error.max(axis=1), .95)),
                peak_recall=detected/total if total else float('nan'),
                peak_precision=detected/predicted if predicted else float('nan'),
                peak_sample_recall=sampled/total if total else float('nan'), peaks=total)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--demo', action='store_true')
    source.add_argument('--data', help='NPZ from data.py')
    p.add_argument('--holdout', help='Exact topology folder name')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--members', type=int, default=3)
    p.add_argument('--budgets', nargs='+', type=int, default=[17,33,65])
    p.add_argument('--test-limit', type=int, default=200)
    p.add_argument('--out', default='results')
    args = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    if args.demo:
        f, y, groups = toy()
    else:
        with np.load(args.data, allow_pickle=False) as d:
            f, y, groups = d['frequency'], d['curves'].astype(np.float32), d['groups']
    if y.ndim != 2 or len(f) != y.shape[1] or len(groups) != len(y) or not np.isfinite(y).all() or np.any(y < 0):
        p.error('Invalid dataset arrays')
    if not np.allclose(np.diff(f), np.diff(f)[0], rtol=1e-3, atol=1e-8):
        p.error('This version requires an evenly spaced frequency grid')
    if args.epochs < 1 or args.members < 2 or args.test_limit < 1 or any(not 5 <= b <= y.shape[1] for b in args.budgets):
        p.error('Check epochs, members (>=2), test-limit and budgets')
    tr, va, te = split(y, groups, args.holdout)
    te = te[:args.test_limit]
    train, val, test = y[tr], y[va], y[te]
    print(f'{len(tr)} train / {len(va)} validation / {len(te)} evaluated test devices')
    models = fit_ensemble(train, val, args.epochs, args.members, max_budget=max(args.budgets))
    pca = pca_fit(train)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.save([m.state_dict() for m in models], out/'ensemble.pt')
    np.savez(out/'split.npz', train=tr, validation=va, test=te, frequency=f)
    records = []
    methods = ['uniform','slope','pca','neural-uniform','smart']
    fig, axes = plt.subplots(len(methods), 1, figsize=(9, 10), sharex=True)
    for budget in args.budgets:
        for method, ax in zip(methods, axes):
            estimate, mask = run(test, budget, method, models, pca)
            record = dict(source='synthetic demo' if args.demo else str(args.data), method=method,
                          budget=budget, devices=len(test), **metrics(test, estimate, mask))
            records.append(record)
            print(method, budget, f"RMSE={record['rmse']:.4f} peak recall={record['peak_recall']:.3f}")
            if budget == args.budgets[-1]:
                ax.plot(f, test[0], color='0.5', label='Hidden truth')
                ax.plot(f, estimate[0], label='Estimate')
                ax.scatter(f[mask[0]], test[0, mask[0]], s=9, label='Measured')
                ax.set_ylabel('|S21|'); ax.set_title(method); ax.legend(loc='upper right', fontsize=7)
    axes[-1].set_xlabel('Frequency (GHz)')
    fig.suptitle(('Synthetic demo' if args.demo else 'Dataset evaluation') + f' • {args.budgets[-1]} samples/device')
    fig.tight_layout(); fig.savefig(out/'comparison.png', dpi=140); plt.close(fig)
    with (out/'metrics.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys()); writer.writeheader(); writer.writerows(records)
    print(f'Results: {out.resolve()}')


if __name__ == '__main__':
    main()
