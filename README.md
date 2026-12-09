# Option A — Colab 3D Image-to-Asset

Run the TripoSR single-image-to-3D pipeline on Google Colab. The notebook automatically downloads and displays TripoSR's official chair sample, then lets you choose GLB/OBJ settings, run inference with a live stage-based progress bar, preview an optional turntable, and download the mesh and run metadata. No file selection is needed.

[![Open Option A directly in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simonjames1537-cloud/option-a-3d-colab/blob/main/option_a_3d_colab.ipynb)
[![Download notebook](https://img.shields.io/badge/Download-Notebook-4285F4?logo=googlecolab&logoColor=white)](https://github.com/simonjames1537-cloud/option-a-3d-colab/raw/refs/heads/main/option_a_3d_colab.ipynb)

The public Colab repository contains the notebook, runner, and telemetry helper, so the launch button opens a complete notebook without requiring a GitHub token. The matching runner in this project is [`bench_3d_asset.py`](bench_3d_asset.py).

## Run it

1. Click **Open Option A directly in Colab**.
2. Select **Runtime → Change runtime type → T4 GPU** (or another CUDA GPU), connect, and run the repository setup and GPU preflight cells.
3. Run the **Load a sample image** cell. It fetches the chair image from the pinned TripoSR source revision and displays it.
4. Choose mesh format and quality options, then click **Run TripoSR**.
5. Download the mesh and `results.json`, or save the complete run directory to Google Drive.

The progress percentage is an approximate phase indicator, not a time estimate; it advances as setup, dependency, model, inference, and export log messages arrive.

To try a different image, change `SAMPLE_IMAGE_URL` in the sample cell to a direct link to an image you are allowed to use.

The default image is [`examples/chair.png`](https://github.com/VAST-AI-Research/TripoSR/blob/107cefdc244c39106fa830359024f6a2f1c78871/examples/chair.png) from the pinned official TripoSR revision.

The first run installs TripoSR's runtime dependencies and downloads model weights, so Internet access is required and setup may take several minutes. The runner uses Python-compatible Pillow, Trimesh, xatlas, and ModernGL versions, installs `rembg[cpu]` with its ONNX Runtime backend for background removal, and builds `torchmcubes` against Colab's active PyTorch instead of pip's isolated build environment. It checks Trimesh compatibility with NumPy 2 before inference. The upstream project estimates about 6 GB VRAM for one image. CPU mode is available but may be very slow.

If dependency installation fails, the notebook now includes the last installer output in the displayed error; `results.json` also records the full run-log path.

## Outputs

Each run is saved under `/content/option_a_3d_asset/<job_id>/` with the mesh, input copy, `results.json`, `meta.json`, `run.log`, and telemetry. A turntable MP4 is included when enabled.

TripoSR's upstream code and weights are released under MIT according to its README. Review upstream terms and confirm you have rights to the input image and intended downstream use.
