# Self-Supervised Dynamic Sparse Training of Restricted Boltzmann Machines for Weather Radar Image Reconstruction

**João Paulo Papa, Clayton Reginaldo Pereira, and Kelton Augusto Pontara da Costa**  
São Paulo State University (UNESP), Bauru, Brazil · SACI 2027 manuscript

How should a model spend a limited number of connections when part of a radar image is missing? Nearby pixels often carry useful information, but a hidden unit connected only to pixels inside the gap loses all observed context. We study when it helps to replace connections during training and when it helps to favor short connections.

## Spatially guided dynamic sparse training (SG-DST)

1. **Create a prediction task.** Hide an 8 × 8 block in a 16 × 16 RGBA patch. The original pixels supply the targets without manual labels.
2. **Initialize the network.** Assign each hidden unit of a Gaussian–Bernoulli restricted Boltzmann machine a spatial center. Sample connections preferentially from nearby pixels.
3. **Train and rewire.** Combine a generative update with a masked reconstruction objective. Replace weak connections using both the magnitude of the reconstruction gradient and spatial proximity, keeping the number of active weights fixed.

Spatial-Static keeps the initial connections. Spatial-Masked allows rewiring without distance weighting. These comparisons separate the effect of rewiring from the effect of favoring nearby pixels during growth.

## Data and evaluation

We use [IPMet/UNESP weather radar images](https://github.com/rafaepires/IPMet-Radar-Dataset) from Bauru, Brazil (revision `18d2573`, CC BY 4.0). The 640 × 640 images depict reflectivity at 3.5 km altitude. The task is to reconstruct rendered images. We do not evaluate rainfall forecasts.

| Split | Frames | Purpose |
| --- | ---: | --- |
| Training | 128 | Learn the model parameters |
| Validation | 64 | Compare 80%, 90%, 95% and 99% sparsity |
| Test | 622 | Evaluate on six held-out days |

Transparent background pixels dominate the images. We therefore report root mean squared error (RMSE) separately for visible and transparent targets, alongside the global score. Lower values indicate better reconstruction.

## Test results

At **95% sparsity**, adding distance weighting to growth reduced visible RMSE by 2.73% but increased global RMSE by 0.72% relative to Spatial-Masked.

At **99% sparsity**, rewiring reduced visible RMSE by 15.56% for SG-DST relative to Spatial-Static. The two rewiring methods performed similarly on visible targets.

| Model at 99% sparsity | Global RMSE | Visible RMSE | Transparent RMSE |
| --- | ---: | ---: | ---: |
| Spatial-Static | 0.12865 | 0.58287 | 0.03312 |
| Spatial-Masked | 0.11571 | 0.49184 | 0.04960 |
| SG-DST | 0.11607 | 0.49215 | 0.05035 |

These results cover three training seeds. Iterative interpolation achieved the lowest global and visible errors overall. The implementation uses dense tensors with masks, so fewer active connections alone do not establish a speed or memory advantage.

## Code availability

The Python implementation is available in this repository. Start with [SG-DST training](run.py), [validation experiments](experiment.py), or the [temporal test](test.py). The [interpolation baselines](baseline.py) and [evaluation routines](evaluate.py) use the same masked inputs for all comparisons.

### Quick start

Use Python 3.12. Run these commands on macOS or Linux to train SG-DST for two epochs at 99% sparsity.

~~~bash
git clone https://github.com/jppbsi/saci2027-radar-rbm.git
cd saci2027-radar-rbm
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --device cpu --epochs 2 --seeds 43 --methods sg_dst --sparsity 99 --out smoke.csv
~~~

The first run downloads the [IPMet dataset](https://github.com/rafaepires/IPMet-Radar-Dataset/tree/18d257304f0a15f322c0c99fcccf6a1009486629) as `ipmet.zip`. To reuse a local archive, pass `--archive /path/to/ipmet.zip` to the training or test command. Keep [audit.csv](audit.csv) alongside the scripts for timestamp selection and pixel hash checks.

### Reproduce the experiments

Run the following from the repository root with the environment active. The full runs take considerably longer than the quick start.

~~~bash
# Main validation comparison at 90% sparsity
python run.py --device cpu --sparsity 90 --out main90.csv --methods dense static rigl masked spatial_static spatial_rigl spatial_masked sg_dst

# Sparsity sweep and residual reconstruction experiments
python experiment.py BC --device cpu

# Train and evaluate the three spatial models at 95% and 99% sparsity
python test.py
python check.py
~~~

The temporal test uses seeds 43, 44 and 45 and 100 epochs per run. It trains from scratch on a fresh clone and reuses existing checkpoints in `weights/` on subsequent runs. Use a fresh directory to retrain. The [consistency check](check.py) recomputes the statistics from per-frame errors and verifies the daily, per-run and aggregate tables. See `test_summary.csv` for mean RMSE and `paired.csv` for pairwise comparisons.

## Contact

For questions about the experiments, please [open an issue](https://github.com/jppbsi/saci2027-radar-rbm/issues).
