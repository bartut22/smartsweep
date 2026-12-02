# SmartSweep

**Learning which RF measurements are worth taking.**

A small, reproducible scientific Python/PyTorch project for adaptive frequency-response measurement. It asks whether learned priors can help reconstruct a filter's transmission curve and find important peaks with fewer frequency queries than classical algorithms.

![A virtual VNA measures a filter at selected frequencies; sparse sampling can miss a narrow peak.](assets/measurement.svg)

A vector network analyzer (VNA) sends a signal at a chosen frequency and measures transmission. For a two-port device, the transmission magnitude is `|S21|`, where S21 relates the outgoing wave at port 2 to the incident wave at port 1 under the reference-impedance termination conditions. This is an amplitude ratio, not power. A full sweep can require thousands of points. SmartSweep replays existing dense responses as a **virtual instrument**; it does not operate real hardware or claim production time savings.

## Setup and smoke test

Python 3.11–3.13, CPU; no GPU, accounts, or API keys needed. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python sweep.py --demo --epochs 2 --budgets 9 17 --out results-demo
```

The optional demo uses synthetic curves solely to check that the pipeline runs without downloading data. It is not evidence of RF performance. Each benchmark writes `metrics.csv`, `comparison.png`, `ensemble.pt` (model weights), and `split.npz` (row indices and frequency grid). Use `python sweep.py --help` for options.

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

**Verification status:** The original dataset was imported successfully on Windows: 21,000 devices, 5,001 frequency points each, covering 1–10 GHz. Training and evaluation completed using the commands above. The benchmark below reports that run. No fabricated-device measurements have been evaluated.
### Physical measurements: next validation

[Mubarak et al., Zenodo](https://doi.org/10.5281/zenodo.23042690) (CC BY 4.0) provides measured on-wafer S-parameters from seven laboratories, including Keysight, spanning 10–1,100 GHz across multiple bands. The MAT files use separate frequency lists. They require a separate adapter, not the microstrip importer. Evaluate these independently after matching native grids and accounting for domain shift; the current simulation benchmark does not validate performance on that dataset. A live VNA adapter is also outside v1.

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

## Results — public microwave filter dataset

The full published simulation dataset was imported, and three independently initialized PyTorch models were trained with a budget of 20 epochs each (seed 42). The benchmark uses 200 held-out devices containing 457 reference peaks. Every method receives the same measurement budget. These are measured software benchmark results on independently simulated RF responses, **not physical VNA measurements**.

| Configuration | Value |
|---|---:|
| Dataset size | 21,000 filters × 5,001 frequencies |
| Training / validation | 14,699 / 3,151 devices |
| Held-out pool / evaluated subset | 3,150 / 200 devices |
| Frequency range | 1–10 GHz |
| Ensemble / epoch budget | 3 models / 20 epochs each |
| Split | Random by device, seed 42 |

### Reconstruction and resonance detection

| Measurements | Method | RMSE ↓ | Peak recall ↑ | Peak precision ↑ | Peak sample recall ↑ |
|---:|---|---:|---:|---:|---:|
| 17 | Uniform | 0.04793 | 12.47% | 17.01% | 17.29% |
| 17 | Slope | 0.07348 | 8.53% | 14.94% | 12.69% |
| 17 | PCA | 0.05947 | 19.47% | 18.50% | 17.29% |
| 17 | Neural-uniform | 0.04202 | 19.69% | 25.14% | 17.29% |
| 17 | SmartSweep | 0.04286 | 22.54% | 28.61% | 20.13% |
| 33 | Uniform | 0.02161 | 32.60% | 36.88% | 35.89% |
| 33 | Slope | 0.03915 | 15.75% | 20.81% | 20.35% |
| 33 | PCA | 0.03264 | 36.98% | 36.11% | 35.89% |
| 33 | Neural-uniform | 0.02034 | 37.20% | 41.67% | 35.89% |
| 33 | SmartSweep | 0.02154 | 40.48% | 44.79% | 39.61% |
| 65 | Uniform | 0.00838 | 63.68% | 66.74% | 65.43% |
| 65 | Slope | 0.01654 | 30.63% | 34.57% | 33.70% |
| 65 | PCA | 0.02577 | 59.30% | 51.62% | 65.43% |
| 65 | Neural-uniform | 0.00935 | 66.74% | 69.16% | 65.43% |
| 65 | SmartSweep | 0.00988 | 68.93% | 70.31% | 68.49% |

At 17 queries (0.34% of the available frequency grid), SmartSweep identifies 103 of 457 peaks versus 57 for uniform interpolation: **80.7% higher relative peak recall** (10.1 percentage points) and 10.6% lower RMSE. Actual sampling near reference peaks improves from 17.29% to 20.13%, a smaller but important improvement. SmartSweep leads all tested methods in peak recall, precision and peak sample recall at each budget.

The results also reveal a trade-off: neural-uniform has lower RMSE than SmartSweep at every budget, and uniform interpolation has the lowest RMSE at 65 queries. At 17 queries SmartSweep still misses most peaks, and at 65 queries its 95th-percentile maximum error is 0.19369, versus 0.15764 for uniform. The results support further investigation, not a claim of production-ready reliability or equivalent accuracy with fewer measurements.

![Five algorithms reconstruct the same held-out simulated filter at 65 measurements per device. Gray is reference, blue is estimate, dots are queried points.](assets/rf-comparison.png)

*One held-out device from the RF benchmark, at 65 queries per method. The image illustrates reconstruction and measurement placement, not aggregate performance. The visible dips are not counted as peaks by the current local-maximum metric.*

[Full benchmark CSV](assets/rf-metrics.csv) includes RMSE, mean and 95th-percentile per-device maximum absolute error, peak recall (matched reference peaks / reference peaks), peak precision (matched predicted peaks / predicted peaks), and peak sample recall (reference peaks with a queried point within the matching radius / reference peaks). At the native grid spacing the radius is 25 indices (45 MHz). The 17-, 33- and 65-query results are not direct measurements of elapsed instrument time.

### Dataset composition

| Topology | Devices |
|---|---:|
| H | 3,000 |
| Rotated Ellipse | 2,000 |
| Rotated Noisy X | 7,063 |
| Rotated Slash | 1,900 |
| Rotated X | 4,500 |
| Slash | 96 |
| X | 441 |
| Y | 2,000 |

The families are imbalanced; random device splitting does not establish generalization to unseen topologies. Next steps are evaluation on the entire held-out pool, per-family and family-holdout results, stronger baselines, and validation against physical measurements. Tune acquisition weights on validation data and reserve fresh test data for subsequent claims.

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

- The original explanatory SVG in `assets/` are provided for unrestricted reuse under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) to the extent applicable; no third-party imagery is embedded in them. The RF comparison plot and CSV are derived from the credited CC BY 4.0 dataset; dataset rights remain with the source authors.
- [PyTorch documentation](https://docs.pytorch.org/docs/stable/index.html) · [NumPy interpolation](https://numpy.org/doc/stable/reference/generated/numpy.interp.html) · [SciPy peak detection](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html).
