# SmartSweep

**Learning which RF measurements are worth taking.**

A small, reproducible scientific Python/PyTorch project for adaptive frequency-response measurement. It asks whether learned priors can help reconstruct a filter's transmission curve and find important peaks with fewer frequency queries than classical algorithms.

![A virtual VNA measures a filter at selected frequencies; sparse sampling can miss a narrow peak.](assets/measurement.svg)

A vector network analyzer (VNA) sends a signal at a chosen frequency and measures transmission. For a two-port device, the transmission magnitude is `|S21|`, where S21 relates the outgoing wave at port 2 to the incident wave at port 1 under the reference-impedance termination conditions. This is an amplitude ratio, not power. A full sweep can require thousands of points. SmartSweep replays existing dense responses as a **virtual instrument**; it does not operate real hardware or claim production time savings.

## Run it

Python 3.11–3.13, CPU; no GPU, accounts, or API keys needed. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python sweep.py --demo --epochs 30 --budgets 9 17 33 65 --out results-demo
```

The demo generates 600 **synthetic toy** curves with two Gaussian peaks. It is not RF simulation or physical data. The run creates `metrics.csv`, `comparison.png`, `ensemble.pt` (model weights), and `split.npz` (row indices and frequency grid). Add `--epochs 2 --budgets 9 17` for a quick smoke test. Use `python sweep.py --help` for options.

## Use the public microwave filter dataset

The primary dataset is [Watts, Theart & Bodenstein, Mendeley Data v2](https://doi.org/10.17632/kxzgzxzw49.2) (CC BY 4.0). It contains 21,000 simulated microstrip filter designs, eight topology families, complex two-port S-parameters and 5,001 frequency points between 1 and 10 GHz. See the [dataset paper](https://doi.org/10.3390/data11100267) and [publisher's import code](https://github.com/Steven-Watts/Microwave-Filter-Dataset-Codebase.). The idealized simulations are not fabricated-device measurements.

1. Download the dataset from [Mendeley](https://data.mendeley.com/datasets/kxzgzxzw49/2) and extract its `Topologies` folder (including MAT files). Images are not needed.
2. Run the importer. It reads `solution.S` and `solution.Freq`, preserving the native grid by default and keeping topology-family names.

```bash
python data.py "path/to/Topologies" filters.npz
python sweep.py --data filters.npz --epochs 20 --budgets 17 33 65 --out results-rf
```

The importer prints the number of curves, frequency range and group counts; verify them against the source. For a full download, expect 21,000 rows and 5,001 columns. Do not treat a smaller number as the full dataset. Start with one topology folder or `--stride 10` if memory is limited; stride changes the measurement grid and may hide narrow peaks. Full-grid training needs several GB of available RAM and can take substantial CPU time. No source data is included in this repo.

`--test-limit 200` is the default for a practical benchmark. Increase it to evaluate more held-out rows. `--holdout "exact folder name"` makes an entire family the test set; get exact names from the importer's printout. The default split is 70/15/15 by row, before random masks; near-duplicate designs across families are not explicitly grouped. Inspect for duplicates before research-grade claims.

**Verification status:** The published schema was checked, and MAT import is tested with local v5/v7.3-style fixtures. The original archive could not be downloaded in the development environment; actual ingestion and RF benchmark results remain unverified. The script raises on unsupported shapes or nonmatching grids rather than silently guessing. If the publisher's layout differs, inspect the provided import example and adjust `mat_solutions` in `data.py`.

### Physical measurements: next validation

[Mubarak et al., Zenodo](https://doi.org/10.5281/zenodo.23042690) (CC BY 4.0) provides measured on-wafer S-parameters from seven laboratories, including Keysight, spanning 10–1,100 GHz across multiple bands. The MAT files use separate frequency lists. They require a separate adapter, not the microstrip importer. Evaluate these independently after matching native grids and accounting for domain shift; do not present the present toy results as validation on that dataset. A live VNA adapter is also outside v1.

## Method

1. A virtual instrument holds each test curve privately; only requested indices are returned to the sampling policy. Every method receives the same number of measurements.
2. A tiny MLP receives a linear interpolation and a binary measurement mask. It predicts a distance-gated correction plus a peak-neighborhood score. Train on randomly masked complete training curves, weighting errors near peaks. Validation selects model checkpoints; three separately initialized models estimate disagreement.
3. SmartSweep begins with five evenly spaced measurements. It chooses the next point by combining ensemble standard deviation, a learned peak score and distance to existing samples. Every fourth adaptive step explores the largest gap. A final reconstruction preserves actual measurements exactly.
4. Evaluate on held-out complete curves, which the policy never receives. Peak locations are defined as local maxima with amplitude prominence at least 0.08; matches must lie within 0.5% of grid length. These are experiment settings, not industry specifications.

| Method | Measurement choice | Reconstruction |
|---|---|---|
| Uniform | Equally spaced | Linear interpolation |
| Slope | Bisect high-change/large-gap intervals | Linear interpolation |
| PCA | Equally spaced | Learned basis + ridge least squares |
| Neural-uniform | Equally spaced | Same neural ensemble |
| SmartSweep | Learned risk + exploration | Same neural ensemble |

Neural-uniform isolates the sampling policy from the reconstruction model. PCA and slope sampling give meaningful non-neural baselines. The risk score is not a calibrated probability or safety guarantee. Rational fitting and Gaussian processes are future comparison baselines, not implemented here.

## Offline demo results

Actual execution on 90 held-out **toy** devices, 30 epochs, three ensemble members, seed 42 (Python 3.13.5, PyTorch 2.10 CPU). These are development results: the architecture was revised after observing the initial demo, so they are not an independent research result. [All metrics](assets/demo-metrics.csv).

| Method | RMSE, 17 points ↓ | Peak recall, 17 ↑ | RMSE, 65 ↓ | Peak recall, 65 ↑ |
|---|---:|---:|---:|---:|
| Uniform | 0.1067 | 16.1% | 0.0168 | 75.0% |
| Slope | 0.1113 | 14.4% | 0.0102 | 79.4% |
| PCA | 0.1180 | 33.3% | 0.0337 | 83.3% |
| Neural-uniform | 0.1049 | 34.4% | 0.0239 | 95.0% |
| SmartSweep | 0.0894 | 37.2% | 0.0280 | 97.2% |

At 17 points SmartSweep had the lowest RMSE. At 65 points, slope interpolation was more accurate and SmartSweep generated more false peaks: its peak precision was 64.8%, versus 79.9% for slope. Peak sample recall (actual measured points near true peaks) was 82.8% for SmartSweep at 65. This trade-off is the reason to benchmark, not hide failures. None of the above establishes real-instrument performance.

![Five reconstructed curves for the same toy device at 65 measurements each.](assets/demo-comparison.png)

The CSV reports RMSE, mean and 95th percentile of per-device maximum absolute error, peak recall, peak precision, and the fraction of true peaks actually sampled nearby. The plot shows one device; do not infer aggregate performance from it. For a meaningful efficiency claim, compare the minimum budgets meeting predeclared error, recall and precision targets on unseen real curves, and measure total instrument wall-clock time.

## Read the code

| File | Responsibility |
|---|---|
| `data.py` | Load MAT files or generate toy curves; split whole devices. |
| `model.py` | Peak labels, masking, interpolation, PyTorch model, training and uncertainty. |
| `sweep.py` | Virtual VNA, selection policies, PCA, evaluation, plots and CLI. |
| `test_sweep.py` | Import, leakage boundaries, measurement counts, preservation, metrics and training tests. |

No web server, configuration framework, or heavyweight application architecture. `python -m unittest -v` runs six offline tests; GitHub Actions is configured to run them on pushes and PRs. The workflow itself has not yet been run on GitHub.

## Limitations and research direction

- Fixed, evenly spaced grid and magnitude only. No phase, complex reconstruction, measurement noise, hardware cost model or SCPI.
- No guarantee of detecting an arbitrarily narrow resonance between samples. Ensemble agreement is not proof of correctness; missed peaks and false peaks both matter.
- Data are idealized; unknown design families and real measurements require separate evaluation. Tune acquisition weights on validation, then freeze the design before a new test.
- Adaptive sweeping and uncertainty estimation are established engineering techniques. This project investigates a specific learned policy, not an invention of adaptive sweep or a Keysight-endorsed product.

## References and image rights

- Dataset: Steven Watts, Rensu Theart, Leanne Bodenstein. *Simulated Scattering Parameter Dataset for a Randomly Generated Non-Parameterized Microstrip Dual-Band Filter between 1 and 10 GHz*, version 2 (2026). [DOI](https://doi.org/10.17632/kxzgzxzw49.2), CC BY 4.0.
- Dataset paper: Watts et al., *Data* 11(10), 267 (2026). [DOI](https://doi.org/10.3390/data11100267).
- Physical measurements: Faisal Ali Mubarak et al., *An Interlaboratory Comparison of On-Wafer S-Parameter Measurements up to 1.1 THz* (2025). [Paper](https://doi.org/10.1109/TTHZ.2025.3537461), [dataset](https://doi.org/10.5281/zenodo.23042690).
- [Public-domain VNA block diagram by ChrisAngove, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Vector_network_analyzer.PNG). External image, not bundled:

  ![Simplified vector network analyzer hardware block diagram (public domain).](https://upload.wikimedia.org/wikipedia/commons/1/15/Vector_network_analyzer.PNG)

- The original explanatory SVG and synthetic benchmark plot in `assets/` are provided for unrestricted reuse under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) to the extent applicable; no third-party imagery is embedded in them. Dataset rights remain with the source authors.
- [PyTorch documentation](https://docs.pytorch.org/docs/stable/index.html) · [NumPy interpolation](https://numpy.org/doc/stable/reference/generated/numpy.interp.html) · [SciPy peak detection](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html).
