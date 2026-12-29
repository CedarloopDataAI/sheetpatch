# Reproduction guide

Run from the repository root in a fresh working copy. Python 3.12 on Linux was used for inference. Start with the [synthetic example](../README.md#try-it-on-cpu), especially before pointing the program at a large scan. The first two checks below require only Python and a SHA-256 utility.

```sh
sha256sum -c research/locked.sha256
python3 research/audit_tables.py
```

The first command checks 31 files, including the weights, evaluation plan, core algorithms and measurement code. The second independently recomputes patch-weighted means, wins and diagnostic counts from the published tables, checks all paired identities and checks the split against the training manifest. It cannot recover node-level percentiles or verify the underlying CT. A full rerun does that.

## Environment

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[research,test,zarr]'
export MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
mkdir -p data/ct
```

The evaluation environment included NumPy 2.5.5, SciPy 1.18.1, matplotlib 3.11.2, PyArrow 27.0.0, Pillow 13.0.0, tifffile 2026.12.12, numcodecs 0.15.2, Zarr 2.18.7 and requests 2.34.2. See [pyproject.toml](../pyproject.toml) for dependency ranges. The installed package includes the inference weights and offline HTML template. The research scripts live in the checkout.

Download only the data relevant to the test you want. The ten compressed ATLAS shards across **all** splits total roughly 4.5 GiB. The three test shards account for about 1.3 GiB. The CT cache for the full study occupied about 10 GiB here, with additional space needed for the training arrays and intermediate results. The public CT scripts request small Zarr chunks from the [Vesuvius Challenge open dataset](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/). No AWS credentials are required. Read the [attribution and license](../NOTICE.md) before use.

## Real gaps

This path uses just PHerc0139, without ATLAS or the external baseline. It downloads the W025 mesh and two CT crops from the matching scan. The `.npz` files also contain the original local geometry for convenience. Inference reads only `ct` and `origin` from these files.

```sh
python research/realcases.py
mesh=data/real/PHerc0139/segments/20250108000000-w025_2025010863/mesh/20250108000000-on-20250728140407-9.362um.tifxyz
sheetpatch inspect "$mesh"
sheetpatch propose "$mesh" --at 135 73 --scan data/real1.npz --out first
sheetpatch propose "$mesh" --at 271 246 --scan data/real2.npz --out second
python research/real_views.py gallery
```

Expect two interior components of nine nodes each. The first report has `preview_only` set to true. The second writes a geometry-only proposal and a change mask. Open `gallery/actual1.html` or `gallery/actual2.html` locally. The same inspection on any supported gap is available via `python -m sheetpatch.review`. That command reruns inference and writes a single stand-alone file.

## Held-out evaluation

```sh
python research/download.py holdout
python research/select_patches.py holdout
python research/fetch_ct.py data/holdout/*.npz
python research/benchmark.py holdout held --data data
python research/report.py held report
python research/separation.py --data data
```

These commands retrieve pinned ATLAS-15k training shards 3, 8 and 15, verify their lengths and SHA-256 digests, then choose only eligible cases. Check `data/holdout.csv` against the [published roster](../results/holdout.csv), allowing for CSV line endings. Each label corresponds to a single 81 × 81 fully observed patch. The scan crop uses only an exterior ring for its bounds. Hidden coordinates are removed from each input before fitting. The evaluation uses the original dense trace for scoring, including for the subsampled test. Use a new directory for `held` and `report` on subsequent runs.

The post hoc separation check reports the nearest points from different patches of a scan, on the whole chart and separately on the large disks. The reference [case table](../results/cases.csv) includes export status and the reason for every refusal. The [summary](../results/summary.json) reports statistics aggregated over all 128 cases for each mask and separately by scroll. Pooled percentiles use individual node errors. The bootstrap resamples whole patches within each scroll. Expect timing and minor floating-point differences across CPUs and library versions.

## Volume Cartographer

This separate comparison runs the unmodified [InpaintSurface.cpp](https://github.com/ScrollPrize/villa/blob/9adb258d71716921549a73e20a0c6a15cc195cf9/volume-cartographer/core/src/InpaintSurface.cpp) and its header from revision `9adb258d71716921549a73e20a0c6a15cc195cf9`. Use the upstream license for those files and the linked executable. Neither is included here. The optional downloader verifies both by SHA-256. Inspect the files before compiling. The bridge is a small binary stdin/stdout adapter. The default library settings are unchanged.

A C++17 toolchain and development headers for Ceres, Eigen, glog, OpenCV core and imgproc are needed. The example assumes standard Debian-style include directories. The comparison used Ceres 2.1.0 and OpenCV 4.6.0 on Linux.

```sh
python research/fetch_vc.py vendor
c++ -O2 -std=c++17 -Ivendor/include -I/usr/include/eigen3 -I/usr/include/opencv4 \
    research/vc_baseline.cpp vendor/src/InpaintSurface.cpp \
    -lceres -lglog -lopencv_imgproc -lopencv_core -o vendor/bridge
python research/external.py holdout external --bridge vendor/bridge --data data --jobs 2
python research/compare_vc.py held external report --data data
cp results/fit.csv results/pilot.csv data/holdout.csv report/
python research/audit_tables.py report
```

The first three shapes are faster than the large disk. For a short smoke test append `--masks coarse` to the external run. For a full comparison rerun without that option. A completed per-case file can be reused after interruption with the **same** inputs, executable and settings. Use a fresh external directory after any change. A broken or incomplete comparison should be investigated before reporting. The final audit above uses the provided training rosters for context and checks the regenerated holdout roster. Use fresh `data/fit.csv` and `data/pilot.csv` if rebuilding all three splits.

## Generate the seven masked examples

```sh
python research/examples.py frames --data data --results report --bridge vendor/bridge
python research/gallery.py frames gallery --data data --results report
python research/site.py gallery site --results report
```

These commands rerun all four surfaces for the predefined selections, including the external baseline. The offline views embed CT textures, scan sections and line coordinates. The PNGs use matching intensity limits and axes across the four columns. Individual view files must have fresh names. The site build requires both real-gap HTML files from the real gaps section, all seven masked examples and the completed VC comparison. Open site/index.html in a browser. The result tables use the original case identities from the roster copied into report/.

## Optional training

Inference uses the bundled checkpoint. To train from scratch, use a separate working directory for generated data if the existing files use different settings. Run from the repository root as above.

```sh
python -m pip install -e '.[training,research]'
for split in fit pilot
do
    python research/download.py "$split"
    python research/select_patches.py "$split"
    python research/fetch_ct.py data/"$split"/*.npz
    python research/training_data.py "$split" --num 14 --jobs 4
done
python research/train.py leaf3 --threads 7 --seed 884160 --width 16 --steps 4300 --batch 12 --lr 0.0017
```

The fit split uses 14 mask draws per trace. The pilot uses three fixed shapes. The [training manifest](../research/training.json) lists the supplied run's configuration and patch labels. Checkpoint 4250, selected using development data, is the frozen model. Use `--model runs/leaf3/step4250.npz` with the benchmark to evaluate a retrained model separately. Do not overwrite the reference weights. CPU kernels and PyTorch versions can change retraining results. Only the supplied checkpoint is identified by the published digest.
