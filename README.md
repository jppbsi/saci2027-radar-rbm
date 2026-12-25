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

We plan to release the experimental code here upon acceptance. The original images are available from the [IPMet Radar Image Dataset](https://github.com/rafaepires/IPMet-Radar-Dataset).

## Contact

For questions about the experiments, please [open an issue](https://github.com/jppbsi/saci2027-radar-rbm/issues).
