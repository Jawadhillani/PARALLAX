# PARALLAX | Jawad Hillani

[**Real-camera study**](https://jawadhillani.github.io/PARALLAX/research/) · [Methods and reproducible training](research/README.md)

A small PyTorch model predicts image position and depth from RGB frames. On an independent CMU Panoptic recording, it reduced matched-point depth error from 41.75 to 26.06 cm. Detection recall was 48.1%, and 3D assignment underperformed epipolar matching. The simulator and webcam below are separate experiments.

**When does a calibration error change which heads get matched?**

PARALLAX compares four ways to match simulated head positions across two cameras. A separate webcam demo estimates depth from frontal face width.

**Quick demo** — Download the repository, extract it and open `index.html` in a browser. The association lab runs offline without dependencies. [View the 27 benchmark conditions](results.csv).

## A 30-second experiment

Keep 24 heads and 5% depth noise. Compare 0 and 8 pixels of vertical shift with rejection disabled, then repeat with a 10 px threshold. Each cell below averages the same 100 synthetic scenes.

| Shift in B | Reprojection F1 | Reprojection F1 with 10 px rejection |
|---|---:|---:|
| 0 px | 0.9675 | 0.7979 |
| 8 px | 0.9675 | 0.5859 |

For a complete assignment π, adding a shift b to every vertical coordinate in B changes total squared error by
`n b² − 2b (Σ yA − Σ yB)`. Every permutation gets the same offset.
The winning assignment therefore stays fixed up to ties. Individual residuals still change. A threshold applied after assignment can reject previously correct pairs.
This result depends on the cost and assignment constraints. Rotation, missing detections and partial assignment deserve separate experiments.

## Reproduce

Run `node benchmark.js > results.csv` with Node 24. This checks assignment, permutation invariance on 50 scenes and the two gated scores, then produces the ungated sweep. Run `python3 smoke.py` with the server running to check HTTP routes.

- Parallel pinhole cameras, 1.2 m baseline, 1000 px focal length. Independent points at 3–10 m, vertical displacement around 0.65 m below the optical axis. Both views observe every point even when markers overlap. The diagram shows scaled image coordinates.
- Independent 1 px Gaussian localization noise per axis. Depth has multiplicative Gaussian noise with factor floored at 0.1. Seeds start at 42 with stride 7919. Camera B is shuffled.
- Hungarian assignment minimizes squared vertical residual, squared A-to-B reprojection error, squared Euclidean distance between lifted points, or a sum of normalized squared residuals in disparity, vertical position and log depth.
- Noise weighting approximates residual variances using the known simulated noise. This favorable assumption needs testing with learned uncertainty. The optional pixel threshold applies only to the first two methods. No reassignment follows rejection.
- Per-scene F1 = 2 × correct / (true pairs + accepted pairs). The bars use a fixed sample even as Next scene changes the example.

## Webcam options

[Open the live demo](https://jawadhillani.github.io/PARALLAX/), select **Camera baseline**, then **Start camera** and allow access. The bundled [jsfeat](https://github.com/inspirit/jsfeat) 0.0.8 Haar cascade runs on the CPU. Frames stay in the browser. The library and frontal-face classifier are in vendor/ with the [MIT license](vendor/LICENSE). The Python server also exposes the older OpenCV endpoint for separate testing.

**Test current frame** reruns detection at eight image scales on a gray background. A detection counts when its center is within 40% of the expected scaled box width from the transformed center. The depth ratio is the original box width divided by the detected width. Relative error compares that ratio with the inverse resize factor. The average includes the reference frame and excludes misses. These correlated samples diagnose scale sensitivity only. They cannot establish real-world depth accuracy.

## Start the local webcam demo

From the repository directory on macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 server.py
```

Open [localhost](http://127.0.0.1:8765), choose **Camera baseline** and click **Start camera**. Stop the server with Ctrl+C.

## Webcam protocol

Use a consenting participant and fixed zoom. Capture the scale at a measured 1 m, then record separate tests at 1.5, 2 and 3 m if space permits. Measure along the optical axis. Keep the participant centered. Repeat with head turns and separately log misses. The displayed mean absolute error covers recorded detections only. Results are in memory.

The webcam demo estimates depth as reference depth × reference box width / current box width. A one-point scale conflates focal length and face size. It cannot establish accuracy on unseen people. Frames are processed in the browser and never saved by the app.

## Next experiment

Collect manual and automatic boxes on identical frames, calibrate camera intrinsics independently, hold out participants, then compare geometry against a learned correction. No neural head detector, temporal tracker or real multi-camera validation is included in this version.
