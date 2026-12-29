# SheetPatch

**Inspect a missing patch of a papyrus surface against its CT scan.** Pick an enclosed hole on a TIFXYZ mesh. SheetPatch estimates where the sheet continues, draws its intersections with the scan and, if its checks pass, writes a separate candidate mesh. Original samples stay fixed.

[Inspect a real gap](https://sheetpatch.beacon.host/actual2.html) · [See why another was withheld](https://sheetpatch.beacon.host/actual1.html) · [Explore nine examples](https://sheetpatch.beacon.host/) · [Reproduce the results](docs/reproduce.md)

On four held-out Herculaneum scrolls the mean absolute error along the reference normal fell **42.3%**, from **0.732** to **0.422 voxels**, compared with a clamped thin plate on the primary disk test. The improvement held on 111 of 128 patches. This measures agreement with a reference surface under artificial masking. The two real holes below have no labels. The method does not detect ink or establish that papyrus exists across a gap.

![Same CT patch with thin plate, Volume Cartographer, SheetPatch and ATLAS. The median improvement was about a quarter voxel.](docs/middle.png)

*PHerc1218, held-out patch 003. Top row shows CT intensity along each surface. The second row intersects each mesh with the same scan slice. The last row measures error against the ATLAS trace. This is the upper middle example by change from the plate. The largest [regression](docs/worst.png) is worth inspecting alongside the [best case](docs/best.png).*

## Try it on CPU

Use Python 3.11 or newer from the repository root. The synthetic example requires no scan downloads, cloud accounts or GPU. Commands below assume a POSIX shell. Use a new output directory for each proposal.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test,zarr]'
python research/example.py demo
sheetpatch inspect demo/example.tifxyz
sheetpatch propose demo/example.tifxyz --at 20 20 --scan demo/example.npz --out demo/out
python -m sheetpatch.review demo/example.tifxyz --at 20 20 --scan demo/example.npz --output demo/check.html
python -m pytest -q
python research/audit_tables.py
```

Open `demo/check.html` in a browser. Switch surfaces at a fixed slice and then step through the stack. Turn the lines off to see the underlying CT. The offline file embeds small scan excerpts, so treat it as derived scan data. The review command writes only this file. Add `--slope-only` to either proposal or review to use the analytic CT estimate without the learned model.

## Two incomplete areas on PHerc0139

The [W025 chart](research/coarse-plan.md) has two enclosed 3 × 3 gaps. Its nodes are about 20 scan voxels apart. These are the only two interior gaps in the selected mesh. Both were reviewed computationally with the same settings. The unmeasured area might contain a physical tear, a different sheet, or an intentional omission. A human must decide what the scan supports.

| Zero-based row, column | Signal and result | Files |
|---|---|---|
| 135, 73 | Central CT support was 0.676 of the rim. Only a preview was written. | [Sections](docs/actual1.png) · [Report](docs/actual1.json) · [Compare](https://sheetpatch.beacon.host/actual1.html) |
| 271, 246 | Central support was 1.002 of the rim. Nine samples proposed. Maximum change from the plate was 5.28 voxels. | [Sections](docs/actual2.png) · [Report](docs/actual2.json) · [Compare](https://sheetpatch.beacon.host/actual2.html) |

The second candidate passed local geometry checks. Those checks cannot resolve ambiguous layers. Compare the neighboring sheet traces before transferring any coordinates. The [reproduction guide](docs/reproduce.md#real-gaps) rebuilds both proposals from public data.

## How it works

1. Discard the missing XYZ values and fit a clamped discrete thin plate with a fixed rim. For sparse charts, build a temporary denser grid to sample the CT.
2. Trace 29 intensity samples along each local normal. Estimate how the intensity pattern shifts between neighboring profiles. Integrate those slopes into a smooth displacement field with fixed boundaries. This helps follow a layer when the strongest nearby peak lies on another sheet.
3. Apply a small residual convolutional model to the profile, slope, mask and curvature channels. Average four rotations and two orientations of the normal. Return the estimates only at missing nodes of the original chart.
4. Test for flips, folds, stretching, support and missing scan coverage. Give the reviewer a change mask and sections. A hard failure stops the export. Weak signal produces a preview only.

The portable model uses NumPy and SciPy. Training used PyTorch and 200 patches from ten scrolls. Forty other patches from two more scrolls supported development. The [evaluation settings](research/settings.md) and [checksums](research/locked.sha256) record the method used on the four test scrolls.

## What was measured

The same 128 patches were evaluated with four masks. Each row averages the absolute normal errors over hidden nodes, in scan voxels. Smaller values indicate closer agreement with the reference. The first row was the primary test. All predictions count, including those withheld by the export checks.

| Mask | Hidden per patch | Harmonic | Thin plate | CT peak | CT slope | SheetPatch | Wins vs plate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Disk, radius 23 | 1,653 | 1.3563 | 0.7323 | 1.1020 | 0.5405 | **0.4223** | 111 |
| Disk, radius 10 | 317 | 0.5101 | 0.2685 | 0.9541 | 0.2530 | **0.2193** | 94 |
| Wavy slit | 681 | 0.5780 | 0.2919 | 0.9701 | 0.2870 | **0.2342** | 104 |
| Sparse 9 × 9 | 9 | 1.6613 | 1.0925 | 0.9878 | 0.7420 | **0.5640** | 116 |

On the primary disk the default hole-filling routine in Volume Cartographer averaged **1.3094** voxels of normal error. SheetPatch, which also uses CT, reduced this by **67.7%** and improved on that routine on **127 of 128** patches. This comparison isolates one routine with fixed settings. It does not evaluate the editor or a human tracing workflow.

[Full comparison with Volume Cartographer](docs/validation.md#volume-cartographer) · [Every held-out case](results/cases.csv) · [Per-scroll results](results/summary.json) · [Failure analysis](docs/validation.md#failure-cases)

### Inspect the four test scrolls

Each image links to an interactive stack. Compare the surface textures, move to another slice, then hide the overlay to check the proposed path. Each panel shows the upper middle case on that scroll when ranked by improvement over the plate. The [selection method](docs/validation.md#example-selection) also identifies the best and worst cases.

| PHerc0175A | PHerc0800 |
|---|---|
| [![Patch 028 on PHerc0175A](docs/PHerc0175A.png)](https://sheetpatch.beacon.host/PHerc0175A.html) | [![Patch 015 on PHerc0800](docs/PHerc0800.png)](https://sheetpatch.beacon.host/PHerc0800.html) |
| **PHerc1218** | **PHerc1447** |
| [![Patch 026 on PHerc1218](docs/PHerc1218.png)](https://sheetpatch.beacon.host/PHerc1218.html) | [![Patch 008 on PHerc1447](docs/PHerc1447.png)](https://sheetpatch.beacon.host/PHerc1447.html) |

## Using your own scan

- Put `x.tif`, `y.tif`, `z.tif` and `meta.json` in the TIFXYZ directory. Planes must share a 2D shape and floating-point type. Use the original two positive scale factors. A triplet with any negative or nonfinite coordinate is missing. Use a zero-based row and column inside a single enclosed component.
- Supply the matching **local** CT volume, with nonnegative intensities and coordinates in voxels of that exact scan level. Choose a 3D Zarr v2 array directory such as `scan.zarr/0`, an NPY volume in `Z,Y,X` order or an NPZ crop with `ct[Z,Y,X]` and `origin[X,Y,Z]`. For a full array the origin is zero. Avoid rescaling and axis swaps. The tool cannot verify registration for you.
- Keep an intact collar around the component. The crop must include the known rim, the normal sampling range and enough CT on both sides. A full local volume is simplest. The two median grid spacings must be in [1.1, 24.5] voxels with a ratio at most 1.65. The gap must fit in 56 × 56 samples after expansion.
- Use a fresh `--out` directory outside the inputs, with its parent already present. Read `report.json` and `sections.png`. If allowed, `proposal.tifxyz` contains geometry only and `changed.tif` marks changed sites with 255. Other missing regions remain as they were. Annotations, textures and downstream derived files are not transferred.
- Review both the proposal and the original data. The learned error scale and transform disagreement are uncalibrated diagnostics. The geometry tests do not rule out self-intersections elsewhere or bridges between distinct sheets.

## Credits and license

Cedarloop Data AI developed this research with substantial AI assistance in code, experiments and writing. Independent of the Vesuvius Challenge organizers. [MIT program license](LICENSE) · [Data, weights, attribution and usage](NOTICE.md)

CT and derived views from Angelotti, Parsons, Johnson, Dal Prà, Rudolph, Tafforeau, Mirone et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, 2026. [Source](https://github.com/ScrollPrize/open-data) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Images are windowed, sampled and annotated. [ATLAS-15k traces](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) by Samir Lerognon, MIT. The learned weights and CT-derived results in this repository are for noncommercial use.
