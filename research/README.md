# Does better depth make a better match?

[Read the results](https://jawadhillani.github.io/PARALLAX/research/) · [Test metrics](test.json) · [Validation metrics](validation.json) · [Diagnostic](ablation.json)

## Data and scope

[CMU Panoptic Studio](https://domedb.perception.cs.cmu.edu/), Joo et al., *Panoptic Studio: A Massively Multiview System for Social Motion Capture*, ICCV 2015. Research use only. Check the dataset terms before downloading. Do not redistribute clips, annotations or local replays. The fetch script uses the HTTP endpoint from the CMU toolbox. It requests about 1.2 GB. Data and weights stay in the ignored data directory.

For each recording we sample HD indices 300 through 895 every five frames in cameras 00_00 and 00_06. Frame indices are treated as zero-based. Synchronized views share an index. Calibration projects COCO19 joint 1 (nose) with confidence over 0.1 into each camera, including lens distortion. Reference depth is camera-axis Z in metres. Only in-frame positive-depth projections count. No per-view visibility mask is available in this protocol. A nose is a head proxy. It can be projected even when hidden.

| Role | Recording | Camera frames |
|---|---|---:|
| Train | 160224_haggling1 and 160226_haggling1 | 480 |
| Validation | 160422_haggling1 | 240 |
| Test | 160906_pizza1 | 240 |

One test clip, repeated subjects and the same studio limit generalization. These are correlated frames. Participant disjointness is unverified. No temporal tracking, dense-crowd claim or deployment benchmark.

## Reproduce from this directory

Tested with Python 3.13 on Apple Silicon. Training uses MPS when available. Hardware and library differences may change the result. Raw data and model checkpoints are excluded.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash fetch.sh
python prepare.py
python train.py
cp data/head.pt data/first.pt
python train.py --augment
python select_threshold.py
python evaluate.py 160422 first.pt .30
python evaluate.py 160906 first.pt .30
python isolate.py
python replay.py
```

Open data/replay.html locally. Drag to rotate and scrub to inspect individual matches. Scripts write fresh results under data/ and leave archived aggregates unchanged.

## Model and evaluation

Six 3×3 convolution blocks with batch normalization and ReLU, then a pointwise four-channel head on a stride-eight grid. Inputs are 384×216 BGR images scaled to [-1,1]. Outputs are a center score, two within-cell offsets and log depth relative to 3 m. Collisions in a cell retain the last target. Focal binary classification loss plus positive-cell L1 regression. AdamW with cosine decay, batch 24, 24 epochs, seed 42. Both runs use flips and brightness jitter. The second adds circular translations and per-channel gain.

Detection uses local maxima and one-to-one matching within 12 resized pixels. At 0.50 the original and augmented models reached 0.1543 and 0.0600 validation F1 ([original](initial.json), [augmented](augmented.json)). We selected the original at 0.30 by validation detection F1 across 0.10–0.50 in 0.05 steps. The test sequence was evaluated after selection. Depth MAE compares the same true positives against a global training median.

Both matchers solve rectangular linear assignments with no rejection. One minimizes absolute dot products of normalized camera-B rays and camera-A epipolar plane normals. The other minimizes Euclidean distance after lifting undistorted rays to world coordinates. A correct pair requires both predictions to match the same annotated person. F1 uses total links and common projected identities. This measures single-frame correspondence, not track stability.

The separate diagnostic retains only correctly detected common identities and excludes frames with fewer than two. It reruns 3D assignment using predicted or reference pixels and depth in all four combinations. These reference-assisted results deliberately exclude false positives and misses.
