# CLIC — Common Line Implied Clustering

**Authors:** Donovan Webb, Sam Clark, and Yuriy Chaban

CLIC is a pipeline for clustering and classifying particle projections from heterogeneous mixtures of macromolecular complexes.

## Overview

CLIC accepts extracted particles and produces homogeneous particle clusters. It can also inspect dendrograms from each batch to observe progressive grouping. When processing RELION output STAR files, the resulting STAR file can be used for 3D reconstruction.

### Accepted inputs

- A directory of individual particles in MRC format
- A particle stack in MRCs format
- A RELION STAR file containing extracted particles

### Pipeline

1. Input particles.
2. Preprocess images (filtering, centering, ctf correction).
3. Generate sinograms from the particles.
4. Use each line of each sinogram as independent input to dimensionality reduction.
5. Score dimensionally reduced lines by closeness.
6. Hierarchically cluster similar lines.
7. Cut the resulting dendrograms to produce particle clusters.

## Installation

CLIC requires Python 3.10 or newer.

To create and activate the Conda environment from the repository root, then install CLIC:

```bash
conda env create -f environment.yml
conda activate clic
python -m pip install -e .
```

Alternatively, install CLIC into an existing Python environment:

```bash
python -m pip install -e .
```

## Usage

Run CLIC with:

```bash
clic-run --dataset DATA_SET [OPTIONS]
```

To run the module directly:

```bash
python -m clic.main --dataset DATA_SET [OPTIONS]
```

### Command-line options

| Option | Description |
|---|---|
| `-h`, `--help` | Show help and exit. |
| `-ds`, `--dataset DATA_SET` | Input MRCs stack, directory of individual MRC particles, or particle STAR file. |
| `-n`, `--num NUM` | Total number of projections to consider. Default: `1000`. |
| `-b`, `--batch-size BATCH_SIZE` | Overlapping batch size. Recommended: between 750 and 2000. |
| `-d`, `--downscale DOWN_SCALE` | Downscale the images before generating sinograms. |
| `-hp`, `--highpass HIGH_PASS` | High-pass filter resolution in angstroms. |
| `-lp`, `--lowpass LOW_PASS` | Low-pass filter resolution in angstroms. |
| `-ps`, `--pixel-size PIXEL_SIZE` | Pixel size in angstroms. Default: `1`. |
| `-tm`, `--tightmask` | Apply a tight mask before filtering. |
| `-cp`, `--centre-particles` | Centre particles if deviations exist in a STAR file. |
| `-ctf`, `--apply-ctf-correction` | Apply CTF correction when CTF data is available. |
| `-fm`, `--filter-method FILTER_METHOD` | Image-filtering method. Default: `butter`. |
| `-c`, `--comps NUM_COMPS` | Number of dimensionality-reduction components. |
| `-nn`, `--nearest-neighbours NUM` | Number of nearest neighbours for UMAP and LLE. Default: `15`. |
| `-md`, `--min-distance DISTANCE` | Minimum distance for UMAP. Default: `0.15`. |
| `-m`, `--model MODEL` | Dimensionality-reduction technique. For example: `PCA`, `UMAP`, `TSNE`, `LLE`, `ISOMAP`, `MDS`,`TRIMAP` or `UMAP+PCA`. |
| `-cm`, `--cluster-method METHOD` | Cluster method when the number of clusters is unknown. Default: `hdbscan`. |
| `-s`, `--save-model` | Save the trained model. |
| `-l`, `--lines NLINES` | Number of sinogram lines. Default: `120`. |
| `-g`, `--gpu` | Run on CUDA-enabled GPU. |
| `-k`, `--clusters NUM_CLUSTERS` | Number of clusters to produce. |
| `-r`, `--snr SNR` | Signal-to-noise ratio applied to projections for testing. |

## Example

```bash
clic-run --dataset /Path/To/PARTICLES/ --num 10000 --batch-size 1000 --model UMAP --comps 10 --gpu --clusters 6
```

This example runs CLIC on 10,000 particles in overlapping batches of 1,000 particles. Dimensionality reduction is performed with UMAP using 10 components, and the dendrogram is cut to produce six clusters.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
