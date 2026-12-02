"""Import the public filter dataset, or create a clearly labeled toy demo."""
import argparse
from pathlib import Path
import numpy as np
import h5py
from scipy.io import loadmat


def toy(n=600, points=257, seed=7):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, points)
    curves = []
    for _ in range(n):
        a, b = rng.uniform(.15, .38), rng.uniform(.60, .85)
        w = rng.uniform(.008, .045, 2)
        y = .03 + .05*x + .65*np.exp(-((x-a)/w[0])**2)
        y += .85*np.exp(-((x-b)/w[1])**2)
        curves.append(y)
    return x*9+1, np.array(curves, dtype=np.float32), np.full(n, 'toy')


def mat_solutions(path):
    """Yield (S, Freq) from MATLAB structs (v5 or v7.3 HDF5)."""
    if h5py.is_hdf5(path):
        with h5py.File(path) as file:
            def walk(node):
                if isinstance(node, h5py.Group):
                    if 'S' in node and 'Freq' in node:
                        s, f = node['S'], node['Freq']
                        if h5py.check_dtype(ref=s.dtype) is not None:
                            for sr, fr in zip(s[()].flat, f[()].flat):
                                if sr and fr:
                                    yield file[sr][()], file[fr][()]
                        else:
                            yield s[()], f[()]
                    else:
                        for key in node:
                            if not key.startswith('#'):
                                yield from walk(node[key])
                elif h5py.check_dtype(ref=node.dtype) is not None:
                    for ref in node[()].flat:
                        if ref:
                            yield from walk(file[ref])
            yield from walk(file)
    else:
        def walk(node):
            if isinstance(node, dict):
                if 'S' in node and 'Freq' in node:
                    yield node['S'], node['Freq']
                else:
                    for value in node.values():
                        yield from walk(value)
            elif isinstance(node, (list, tuple)) or (isinstance(node, np.ndarray) and node.dtype == object):
                for value in np.asarray(node, dtype=object).flat:
                    yield from walk(value)
        yield from walk(loadmat(path, simplify_cells=True))


def transmission(s, f):
    """Convert complex S matrix to |S21|; source frequency units Hz or GHz."""
    s, f = np.asarray(s), np.asarray(f, dtype=float).ravel()
    if s.dtype.names and {'real', 'imag'} <= set(s.dtype.names):
        s = s['real'] + 1j*s['imag']
    if s.shape == (2, 2, len(f)):
        y = np.abs(s[1, 0, :])
    elif s.shape == (len(f), 2, 2):  # MATLAB HDF5 reverses dimensions
        y = np.abs(s[:, 0, 1])
    else:
        raise ValueError(f'Unexpected S shape {s.shape}; frequency length {len(f)}')
    if f.max() > 1e6:
        f = f / 1e9
    if not np.isfinite(f).all() or not np.isfinite(y).all() or np.any(np.diff(f) <= 0):
        raise ValueError('Invalid frequency grid or response')
    return f, y.astype(np.float32)


def import_filters(root, stride=1):
    curves, groups, grid = [], [], None
    for path in sorted(Path(root).rglob('*.mat')):
        for s, f in mat_solutions(path):
            f, y = transmission(s, f)
            if grid is None:
                grid = f
            if grid.shape != f.shape or not np.allclose(grid, f, rtol=0, atol=1e-7):
                raise ValueError(f'Mismatched frequency grid: {path}')
            curves.append(y[::stride])
            groups.append(path.parent.name)
    if not curves:
        raise ValueError('No S/Freq structs found. Point to the extracted Topologies folder.')
    return grid[::stride], np.stack(curves), np.array(groups)


def split(curves, groups, holdout=None, seed=42):
    """Split whole devices before masking; optionally hold out a family."""
    idx = np.random.default_rng(seed).permutation(len(curves))
    if holdout is not None:
        test = idx[groups[idx] == holdout]
        pool = idx[groups[idx] != holdout]
        cut = int(.85*len(pool))
        train, val = pool[:cut], pool[cut:]
    else:
        a, b = int(.7*len(idx)), int(.85*len(idx))
        train, val, test = idx[:a], idx[a:b], idx[b:]
    if min(map(len, (train, val, test))) == 0:
        raise ValueError('Empty split; check dataset size and --holdout name')
    return train, val, test


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', help='Extracted Topologies folder')
    p.add_argument('output', help='Output .npz path')
    p.add_argument('--stride', type=int, default=1, help='1 preserves all frequencies')
    a = p.parse_args()
    if a.stride < 1:
        p.error('stride must be positive')
    f, y, groups = import_filters(a.root, a.stride)
    np.savez_compressed(a.output, frequency=f, curves=y, groups=groups)
    print(f'{len(y)} devices, {len(f)} points, {f[0]:g}–{f[-1]:g} GHz')
    print(np.unique(groups, return_counts=True))
