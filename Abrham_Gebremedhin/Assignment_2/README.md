# Student Engagement Clustering

A small, reproducible study that runs eight clustering algorithms on the same synthetic
student-engagement data. The goal is not to find the "best" algorithm in general, but to see
how different families behave on one realistic, overlapping dataset when preprocessing,
parameters and evaluation are held constant.

This is a cleaned-up second version of the original `Student-Engagement-All-Algorithms`
assignment. All eight algorithms are still here. The dataset, code layout, evaluation and
documentation are new. The original project is left unchanged next to this one.

## Contents

- [What the project does](#what-the-project-does)
- [Dataset](#dataset)
- [Project layout](#project-layout)
- [Algorithms](#algorithms)
- [Setup and run](#setup-and-run)
- [How results are evaluated](#how-results-are-evaluated)
- [Results](#results)
- [Figures](#figures)
- [Limitations](#limitations)
- [Reproducibility](#reproducibility)
- [Changes from the original version](#changes-from-the-original-version)

## What the project does

1. Generates a synthetic dataset of 600 students with four overlapping engagement patterns.
2. Imputes missing values, standardizes the eight indicators and keeps a PCA view for plots.
3. Runs K-Means, K-Medoids, Agglomerative, Divisive, DBSCAN, HDBSCAN, Gaussian Mixture and
   Spectral clustering.
4. Scores every partition with internal metrics, records noise and runtime, and compares the
   partitions with each other.
5. Writes cluster assignments, metrics, profiles and figures to `results/`, then checks that
   every expected file was produced.

The data are synthetic. No real students are involved, and no target label is stored or used
during clustering.

## Dataset

`data/student_engagement.csv` has 600 rows and 9 columns. `student_id` is only an identifier.

| Column | Range | Meaning |
|---|---|---|
| `student_id` | `S001`–`S600` | Anonymous ID, not a feature |
| `attendance_rate` | 0–100 | Share of classes attended |
| `study_hours_per_week` | 0–40 | Independent study hours per week |
| `assignment_completion_rate` | 0–100 | Share of assignments submitted |
| `class_participation` | 0–10 | Participation score |
| `learning_platform_activity` | 0–100 | Weekly LMS activity |
| `quiz_average` | 20–100 | Average quiz result |
| `resource_usage` | 0–100 | Use of learning resources |
| `interaction_frequency` | 0–10 | Weekly peer and instructor interactions |

### How the data are generated

`data/generate_dataset.py` uses a fixed seed (2026) and builds four latent profiles:

| Profile | Students | Academic engagement | Social engagement |
|---|---:|---|---|
| Highly engaged | 140 | High | High |
| Quiet high achievers | 170 | High | Low |
| Socially engaged, low submission | 140 | Moderate | High |
| Disengaged | 150 | Low | Low |

Values inside each profile are correlated through a shared engagement factor, so a student
with high attendance also tends to submit more work and score better, but not perfectly. The
profiles overlap in every indicator, which keeps the problem from being a set of obvious,
well-separated blobs.

Two realistic imperfections are added:

- **24 atypical records (4%)** have one or two indicators shifted, such as a generally
  disengaged student with a surprisingly high quiz score.
- **18 missing values** (9 each in `learning_platform_activity` and `resource_usage`)
  simulate incomplete LMS records.

The latent profile names are never written to the CSV. They are used only after clustering, to
help interpret what the algorithms found.

### Basic statistics

| Indicator | Mean | SD | Min | Max |
|---|---:|---:|---:|---:|
| Attendance rate (%) | 71.2 | 20.6 | 13.1 | 100.0 |
| Study hours / week | 10.2 | 6.8 | 0.0 | 24.8 |
| Assignment completion (%) | 65.6 | 27.4 | 2.4 | 100.0 |
| Class participation (0–10) | 4.8 | 3.1 | 0.0 | 10.0 |
| Platform activity (0–100) | 56.0 | 25.4 | 0.0 | 100.0 |
| Quiz average (%) | 63.5 | 20.2 | 20.0 | 100.0 |
| Resource usage (0–100) | 52.3 | 24.1 | 0.0 | 100.0 |
| Interactions / week (0–10) | 4.7 | 3.1 | 0.0 | 10.0 |

Pairwise correlations run from 0.20 to 0.89. There is a strong general engagement gradient,
plus weaker social and academic signals that do not simply repeat it. That mix is what makes
the algorithm comparison worth doing.

## Project layout

```text
student-engagement-clustering/
├── algorithms/
│   ├── base.py                     shared result type
│   ├── centroid_based/             kmeans.py, kmedoids.py
│   ├── hierarchical/               agglomerative.py, divisive.py
│   ├── density_based/              dbscan.py, hdbscan.py
│   ├── model_based/                gaussian_mixture.py
│   └── graph_based/                spectral.py
├── data/
│   ├── generate_dataset.py
│   └── student_engagement.csv
├── preprocessing/                  loading, imputation, scaling, PCA
├── evaluation/                     metrics, comparison tables, ARI
├── visualization/                  shared style and plotting modules
├── results/
│   ├── figures/                    dataset-level figures
│   ├── individual/                 assignments, metrics and one figure per algorithm
│   ├── comparison/                 combined tables and comparison figures
│   └── run_metadata.json
├── config.py                       paths, feature list, run parameters
├── main.py                         end-to-end pipeline
├── requirements.txt
└── README.md
```

Each algorithm module only receives the prepared matrix and returns labels plus diagnostics.
Loading, cleaning and scaling happen once in `preprocessing/`, so every method sees the same
input. Saving files and making plots are handled by `main.py` and the visualization modules,
not repeated in eight separate scripts.

## Algorithms

| Algorithm | Family | Short description |
|---|---|---|
| K-Means | Centroid | Minimizes distance to cluster means; 25 restarts |
| K-Medoids (PAM) | Centroid | Uses real points as centres; BUILD + SWAP |
| Agglomerative | Hierarchical | Ward linkage, merging bottom-up |
| Divisive | Hierarchical | Greedy top-down split of the largest-SSE cluster |
| DBSCAN | Density | Dense regions with a global `eps`; marks noise |
| HDBSCAN | Density | Builds a density hierarchy and extracts persistent groups |
| Gaussian Mixture | Model | EM fit of full-covariance Gaussian components |
| Spectral | Graph | RBF similarity graph plus spectral embedding |

A few implementation notes:

- **K-Medoids** is written as PAM with a greedy BUILD step and best-improvement SWAP. It uses
  Euclidean distances from SciPy. `scikit-learn-extra` is not required.
- **Divisive** clustering has no standard scikit-learn implementation. This version splits
  the cluster with the largest within-cluster SSE using a small 2-means fit, then repeats.
  It is a valid but greedy heuristic, and its lower score reflects that.
- **HDBSCAN** comes from `sklearn.cluster`, so the separate `hdbscan` package is not needed.
- **Spectral** clustering uses an RBF kernel with the median-distance heuristic,
  `gamma = 1 / (2 * median_distance^2)`, rather than a hand-tuned width.
- **DBSCAN** uses `eps = 1.2` and `min_samples = 8`. On this 600-row sample the median
  8-nearest-neighbour distance is about 1.09. An `eps` of 0.9 labels 338 students as noise,
  while 1.4 collapses everything into one cluster. At 1.2 the method finds three dense
  groups and 3.8% noise.

## Setup and run

Tested on Windows with Python 3.14. Python 3.11 or newer is recommended.

```bash
cd student-engagement-clustering
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

The pipeline creates the dataset only if it is missing, runs all eight algorithms, writes
every result and verifies the output list. It exits with code 0 on success.

Useful options:

```bash
python main.py --regenerate-data     # rebuild the CSV from the fixed seed
python main.py --seed 7 --k 5        # change the algorithm seed or number of clusters
python data/generate_dataset.py      # generate only the dataset
```

Running from the parent folder also works:

```bash
python student-engagement-clustering/main.py
```

A full run takes well under a minute. Most of that time is spent drawing figures.

## How results are evaluated

Three internal metrics are reported for each partition:

| Metric | Better when | What it captures | Main weakness |
|---|---|---|---|
| Silhouette | Higher | How close points are to their own cluster versus the next one | Favours compact, convex clusters |
| Davies–Bouldin | Lower | Worst-case within-cluster spread relative to separation | Assumes roughly convex groups |
| Calinski–Harabasz | Higher | Between-cluster versus within-cluster dispersion | Tends to grow with the number of clusters |

These metrics use only the features and the labels. They describe how tidy a partition is,
not whether it is educationally meaningful.

For DBSCAN and HDBSCAN, points labelled `-1` are noise. Metrics are computed on clustered
points only, and the noise count is always shown next to the score. If a run finds fewer than
two clusters, or every point becomes its own cluster, the metrics are returned as undefined
with an explanation instead of a made-up number.

The main comparison fixes `k = 4` for methods that need a cluster count. Density methods are
free to discover their own number of groups. Agreement between partitions is measured with
the Adjusted Rand Index (ARI), which ignores how clusters are numbered.

## Results

These numbers are from the run stored in `results/` (dataset seed 2026, algorithm seed 42,
`k = 4`). Times are from one machine and will vary slightly.

### Overall comparison

| Algorithm | Clusters | Noise | Silhouette | Davies–Bouldin | Calinski–Harabasz | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| K-Means | 4 | 0 | 0.4484 | 0.8327 | 694.80 | 0.26 |
| K-Medoids (PAM) | 4 | 0 | 0.4465 | 0.8376 | 690.00 | 0.21 |
| Agglomerative (Ward) | 4 | 0 | 0.4412 | 0.8485 | 679.33 | 0.01 |
| Divisive | 4 | 0 | 0.4089 | 0.8684 | 575.90 | 0.82 |
| DBSCAN | 3 | 23 (3.8%) | 0.4324 | 0.8802 | 591.74 | 0.09 |
| HDBSCAN | 3 | 55 (9.2%) | 0.4364 | 0.8548 | 550.63 | 0.01 |
| Gaussian Mixture | 4 | 0 | 0.4419 | 0.8428 | 681.74 | 0.23 |
| Spectral | 4 | 0 | 0.4437 | 0.8265 | 679.88 | 0.19 |

The full table is in `results/comparison/algorithm_comparison.csv`.

Five methods land within 0.01 silhouette of each other: K-Means, K-Medoids, Spectral, GMM
and Ward. K-Means has the best silhouette, Spectral has the best Davies–Bouldin value, and
the difference is too small to call one algorithm the winner. Divisive clustering is clearly
behind the others, but it still finds four interpretable groups.

DBSCAN and HDBSCAN do not come out ahead here. They find three groups, exclude 4% to 9% of
students as noise, and score slightly lower than the four-cluster methods. That is a real
result, not a bug: the two academically strong profiles overlap enough to form one dense
region at this sample size.

### What the K-Means clusters look like

Cluster numbers are arbitrary. The profiles are what matter. K-Means is shown because it is
easy to read; Ward, K-Medoids, GMM and Spectral find very similar groups.

| Indicator | Highly engaged (n=143) | Socially engaged (n=136) | Quiet achievers (n=169) | Disengaged (n=152) |
|---|---:|---:|---:|---:|
| Attendance rate (%) | 89.7 | 66.2 | 85.4 | 42.7 |
| Study hours / week | 17.0 | 4.9 | 14.3 | 3.9 |
| Assignment completion (%) | 91.6 | 49.1 | 88.0 | 31.0 |
| Class participation (0–10) | 7.8 | 7.5 | 2.6 | 2.0 |
| Platform activity (0–100) | 78.2 | 72.9 | 54.2 | 22.3 |
| Quiz average (%) | 81.9 | 52.8 | 79.0 | 38.6 |
| Resource usage (0–100) | 76.0 | 51.9 | 60.9 | 21.0 |
| Interactions / week (0–10) | 7.6 | 7.6 | 2.4 | 1.9 |
| Share of students | 23.8% | 22.7% | 28.2% | 25.3% |

Source: `results/comparison/cluster_profiles.csv`.

The groups are easy to name:

- **Highly engaged:** strong on both academic and social indicators.
- **Socially engaged, low submission:** active in class and online, but weak assignment and
  quiz results.
- **Quiet high achievers:** good grades and attendance, little participation or interaction.
- **Disengaged:** low across the board.

The cluster sizes are close to the generator's design (140/140/170/150). That is a useful
sanity check, not external validation, since the data were built by us.

DBSCAN and HDBSCAN produce a different but sensible picture. They merge the highly engaged
and quiet achiever profiles into one group of about 304 or 305 students, depending on the
method, and keep the socially engaged and disengaged groups separate.

### Choosing k

`results/comparison/model_selection_diagnostics.csv` reports K-Means inertia and silhouette,
and GMM BIC and silhouette, for k = 2 to 7:

| k | K-Means inertia | K-Means silhouette | GMM BIC | GMM silhouette |
|---:|---:|---:|---:|---:|
| 2 | 2477.71 | 0.4316 | 8182.48 | 0.3922 |
| 3 | 1614.17 | 0.4222 | **8176.91** | 0.4216 |
| **4** | **1067.31** | **0.4484** | 8230.12 | **0.4419** |
| 5 | 994.25 | 0.3783 | 8417.50 | 0.3528 |
| 6 | 931.57 | 0.3017 | 8556.17 | 0.2695 |
| 7 | 876.54 | 0.2255 | 8447.65 | 0.1851 |

Silhouette peaks at k = 4 for both K-Means and the GMM. The elbow is less clear: inertia
drops quickly up to 4 and then flattens. BIC prefers the simpler three-component model. The
comparison uses k = 4 because silhouette, the elbow and the generator's four profiles all
point that way, but the disagreement is reported rather than hidden.

### Agreement between algorithms

| Pair | ARI |
|---|---:|
| K-Means ↔ K-Medoids | 0.97 |
| Ward ↔ Gaussian Mixture | 0.96 |
| K-Means ↔ Spectral | 0.95 |
| K-Means ↔ Ward | 0.94 |
| DBSCAN ↔ HDBSCAN | 0.93 |
| K-Means ↔ Divisive | 0.85 |
| Divisive ↔ HDBSCAN | 0.52 |

The full matrix is in `results/comparison/pairwise_agreement.csv`.

The partitional and graph methods agree closely (ARI 0.92–0.97), so they are finding roughly
the same four groups. Ward and GMM are very close but not identical. Divisive clustering
differs more, which matches its greedy split strategy. DBSCAN and HDBSCAN agree strongly with
each other but less with the four-cluster methods, mainly because they merge two profiles.

## Figures

All figures are written to `results/`.

Dataset-level:

- `results/figures/feature_distributions.png`
- `results/figures/correlation_heatmap.png`
- `results/figures/pca_overview.png`

Per algorithm (PCA scatter plus a profile heatmap):

- `results/individual/figures/01_kmeans.png` through `08_spectral.png`
- `results/individual/figures/03_agglomerative_dendrogram.png`

Comparison:

- `results/comparison/metric_comparison.png`
- `results/comparison/cluster_size_distribution.png`
- `results/comparison/pairwise_agreement.png`
- `results/comparison/model_selection_diagnostics.png`

![PCA overview](results/figures/pca_overview.png)

![K-Means clusters](results/individual/figures/01_kmeans.png)

![Metric comparison](results/comparison/metric_comparison.png)

![Agreement heatmap](results/comparison/pairwise_agreement.png)

The scatter plots use a two-component PCA projection that keeps 86.4% of the variance
(PC1 64.9%, PC2 21.5%). The projection is only for drawing. Clustering always happens in the
full eight-dimensional standardized space, so distances in the plots are approximate and
clusters can look more or less separate than they really are.

## Limitations

1. **The data are synthetic.** Correlations and ranges are plausible, but nothing here is a
   claim about real students or institutions.
2. **The metrics are internal.** There is no external ground truth. Matching the four
   designed profiles is a sanity check, not proof that the partition is correct.
3. **k is fixed for most methods.** K-Means, K-Medoids, Ward, Divisive, GMM and Spectral all
   use k = 4. A different k would change the scores and some interpretations.
4. **Divisive clustering is a heuristic.** It splits the largest-SSE cluster with 2-means.
   Early splits are never revisited, so the result is not globally optimal.
5. **Density methods behave differently.** DBSCAN depends on one global `eps`; HDBSCAN
   depends on a minimum cluster size. Both mark noise and both merge the two academic
   profiles on this dataset.
6. **The metrics have biases.** Silhouette and Davies–Bouldin favour compact convex groups,
   and Calinski–Harabasz tends to reward more clusters.
7. **This does not scale forever.** PAM is O(k·n²) per iteration, spectral clustering builds
   an n×n matrix, and hierarchical methods store pairwise distances. All are fine for 600
   students.
8. **Timings are indicative.** They come from one machine and one run and measure the
   clustering call, including Python and library overhead but not file writing or plotting.

## Reproducibility

- Dataset seed: **2026** in `data/generate_dataset.py`.
- Algorithm seed: **42** in `config.RunConfig`.
- Dataset SHA-256 and library versions are saved in `results/run_metadata.json`.
- Every algorithm receives the same imputed, standardized matrix.
- `main.py` checks 39 expected outputs and prints
  `Verification passed: 39 output files are present`.
- A clean run was tested by deleting `results/` and the CSV, then running `python main.py`.
  It rebuilt everything and exited with code 0.
- Re-running with the same settings reproduces the same assignments and metrics. Only the
  recorded execution times change.

## Changes from the original version

The original assignment lives in `../Student-Engagement-All-Algorithms`. This version keeps
its eight algorithms but changes the surrounding work:

| Area | Original | This version |
|---|---|---|
| Structure | Eight scripts with repeated setup | Shared packages and one pipeline in `main.py` |
| Data | 4 features, 3 simple profiles | 8 indicators, 4 overlapping profiles, noise and missing values |
| Preprocessing | Scaling only | Validation, median imputation, scaling, PCA for plots |
| K-Medoids | Custom alternating update | PAM with BUILD and SWAP |
| Divisive | `BisectingKMeans` one-liner | Explicit largest-SSE split with documented limits |
| Evaluation | Silhouette only | Three internal metrics, noise counts, runtime, k diagnostics, ARI |
| Output | One CSV and one plot per script | Assignments, metrics, profiles, comparison tables and figures |
| Documentation | None | This README |
