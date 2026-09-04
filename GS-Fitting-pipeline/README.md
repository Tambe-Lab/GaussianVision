# 2D Gaussian Splatting — Fitting Pipeline

This folder provides a parallelized 2D Gaussian Splatting (2DGS) fitting pipeline for converting images into compact Gaussian representations.

---

## 🔧 Environment Setup

The CUDA rasterizer depends on [glm](https://github.com/g-truc/glm), which is vendored as a git
submodule, so clone recursively:

```bash
git clone --recursive https://github.com/<your-org>/GaussianVision.git
cd GaussianVision/GS-Fitting-pipeline

# Already cloned without --recursive? Fetch the submodule now:
git submodule update --init --recursive
```

```bash
# Create conda environment
conda create -n gs_env python=3.10 -y

# Activate environment
conda activate gs_env

# Prevent user-site contamination
export PYTHONNOUSERSITE=1

# Install dependencies
pip install -r requirements.txt

# Compile CUDA kernels
./compile_cuda.sh
```

## Image Fitting Example

```bash
# Activate environment
conda activate gs_env

# Run parallel 2DGS fitting
python3 train_parallel_image.py \
    -d data/imagenet-mini-samples \
    --num_points 1600 \
    --iterations 2000 \
    --save_imgs \
    --batch_size 5
```

This will fit 5 images from the imagenet-mini-samples folder using 1600 points and 2000 iterations for each. It will also save in logs/:

* the “fitted” (ie, reconstructed) images
* the training report train.txt, containing batch-level stats (fitting time, batch PSNR, batch MS-SSIM)
* the GS tensor representing this batch (in .pth.tar and also in .npy format). We have been primarily working with the .pth.tar.

---

## 📦 Large-Scale Fitting from `.tar` Shards

Fitting a folder of loose image files does not scale to web-scale corpora. For large datasets we
read [WebDataset](https://github.com/webdataset/webdataset) `.tar` shards and stream them through
the same fitting pipeline, writing one output shard per input shard.

Both scripts expect each input shard to hold `.jpg`/`.txt` pairs sharing a basename — the standard
WebDataset layout used by DataComp, LAION, and similar corpora:

```
00000000.tar
├── 000000000.jpg
├── 000000000.txt      # caption
├── 000000001.jpg
├── 000000001.txt
└── ...
```

### Dense fitting — `train_parallel_tar_json.py`

Every image is fitted with the full budget of `--num_points` Gaussians.

```bash
python3 train_parallel_tar_json.py \
    --tars example_tar/00000000.tar \
    --output_dir fitted/ \
    --num_points 1600 \
    --iterations 1000 \
    --batch_size 2048
```

Multiple shards can be given at once via brace expansion (quote the pattern so the shell does not
expand it first):

```bash
python3 train_parallel_tar_json.py \
    --tars "shards/{00000000..00000008}.tar" \
    --output_dir fitted/ \
    --num_points 1600 \
    --iterations 1000 \
    --batch_size 2048
```

For each input shard this writes `fitted/<shard-name>.tar` containing, per batch:

| Member | Contents |
|---|---|
| `batch_XXXXX.pth` | Splat tensor `[B, N, 8]` in **float16** — channels are `means` (2) + `cov2d` (3) + `rgbs` (3) |
| `batch_XXXXX.json` | The batch's captions as a JSON list, index-aligned with the splats |

Captions are stored as JSON rather than newline-delimited `.txt` on purpose: a caption containing an
internal newline would otherwise split into two entries and silently desync from its images.

A shard whose output `.tar` already exists is skipped, so an interrupted run can simply be relaunched
to resume.

### Sparse fitting (with pruning) — `train_parallel_tar_json_sparse.py`

Same interface and same output layout, with two additions:

* the model (`gaussianlig_sparse.LIG`) adds an **L1 penalty on Gaussian colors** during fitting, which
  drives the contribution of redundant Gaussians toward zero;
* after fitting, `sparsify_splats()` **prunes** Gaussians whose luminance-weighted color magnitude
  falls below a threshold, keeping the survivors contiguous at the front.

```bash
python3 train_parallel_tar_json_sparse.py \
    --tars example_tar/00000000.tar \
    --output_dir fitted_sparse/ \
    --num_points 1600 \
    --iterations 1000 \
    --batch_size 2048
```

The splat tensor is one row taller — `[B, N+1, 8]` — because the count of surviving Gaussians is
stored alongside the data:

* `out[:, 0, 0]` — number of valid splats for that image
* `out[:, 1 : n_valid+1]` — the surviving splats, contiguous
* `out[:, n_valid+1 :]` — zero padding

so a consumer reads the count first and slices off the padding. A floor of `min_keep_ratio` (default
5% of `--num_points`) guarantees no image is pruned to nothing. Each batch also prints its pruning
rate (avg / min / median / max %) so you can tune the threshold.

Pruning strength is set in the `sparsify_splats(...)` call inside `main()` (`threshold=0.05`,
`use_luminance=True`); raise the threshold to prune harder.

### Shared options

| Flag | Default | Meaning |
|---|---|---|
| `--tars` | — | Input shard path or brace-expandable pattern |
| `--output_dir` | *required* | Where the fitted output shards are written |
| `--num_points` | `196` | Gaussians per image |
| `--iterations` | `2000` | Fitting iterations per batch |
| `--batch_size` | `4096` | Images fitted in parallel — the main GPU-memory knob |
| `--lr` | `0.018` | Learning rate |
| `--n_scales` | `1` | Number of residual scales (multi-scale LIG cascade) |
| `--ycrcb` | `False` | Fit in YCbCr instead of RGB |
| `--log_path` | `logs` | Where per-batch PSNR / MS-SSIM reports are written |

> **Note:** `--batch_size` here is images-per-fit, not a gradient batch — every image in the batch
> gets its own independent set of Gaussians. Larger is faster until you run out of GPU memory.

---

## 🙏 Acknowledgements

This pipeline builds directly on the work of several excellent open-source projects. We are grateful to their authors for releasing high-quality code that made this work possible:

* **[gsplat](https://github.com/nerfstudio-project/gsplat)** — our batched 2D CUDA rasterizer in `gsplat2d/` is derived from gsplat's differentiable Gaussian rasterization kernels and Python bindings.
* **[GaussianImage](https://github.com/Xinjie-Q/GaussianImage)** — for the 2D Gaussian image-fitting formulation, training loop, and evaluation utilities that our fitting code is based on.
* **[LIG](https://github.com/hku-medai/lig)** — for the multi-scale / large-image Gaussian representation that our `LIG` model and residual scale-cascade follow.

Please consider citing and starring these repositories if you find this pipeline useful.
