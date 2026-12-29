# What can be recovered from an enclosed hole?

**Question.** Given a traced surface around a missing region and a CT scan in the same coordinate system, can a local correction recover missing points more accurately than interpolation? The operational use is to give a reviewer a candidate before a surface is sampled for flattening and later inspection. There is no ink detector here.

On the main test the mean reduction in absolute normal error was **0.3100 scan voxels per missing node**. The 95% paired patch bootstrap interval for this reduction was **[0.2575, 0.3641]**. The result compares the fixed SheetPatch model and a clamped thin plate. It measures agreement with an approximate surface trace.

[Study plan](../research/study-plan.md) · [Sparse grid extension](../research/coarse-plan.md) · [Frozen settings](../research/settings.md) · [Reproduction](reproduce.md) · [Interactive plots](https://sheetpatch.beacon.host/#compare)

## Data and separation

The three sets below use disjoint scroll IDs. A scroll is a much larger unit than an 81 × 81 patch. The selection uses patch IDs, the dataset eligibility flag, a stable ordering and the existence of a complete block near the center. The complete-block criterion favors parts of a chart that can already be traced. This affects how well these tests represent genuinely missing regions.

| Role | Patches | Scroll IDs |
|---|---:|---|
| [Fit](../results/fit.csv) | 200 | PHerc0306B, 0343, 0358, 0483A, 0814, 0826, 0846A, 0846B, 1203, 1545 |
| [Model selection](../results/pilot.csv) | 40 | PHerc0009B, 0125 |
| [Test](../results/holdout.csv) | 128 | PHerc0175A, 0800, 1218, 1447 |
| [Unlabeled examples](../research/realcases.py) | 2 gaps | PHerc0139, W025, 9.362 µm |

The roster identifies the shard, row, source ID, scan URI and subpatch offsets. The ATLAS snapshot is pinned. Only records with `3DINK_PRIZE_ALLOWED` set to true enter the masked experiments. The four test scrolls were reserved while selecting the model. The plans and checksums were kept locally before scoring. They are not an independently timestamped preregistration.

Each mask zeros out access to all three coordinates on its missing sites. The model gets CT and the observed part of the chart. Scan bounds come from a known exterior ring. The missing coordinates enter only the evaluation. The [post hoc separation check](../research/separation.py) compares the nearest reference nodes across different selected patches in each scan. The closest pair in the four tests was 8.02 voxels apart on the full patches and 9.18 on the primary disks. A shared scan can still introduce correlation.

## Measurement

For a missing grid cell with reference point **r**, estimate **p** and unit normal **n** of the reference chart, the primary error is `abs(dot(p − r, n))`. The second error is `norm(p − r)`, including tangential displacement. Normals use smoothed derivatives of the full reference chart. Unit normals used for inference instead come from the provisional surface. Coordinates and distances are in scan voxels.

The primary mask removes the 1,653 sites within radius 23 centered on the 81 × 81 chart. This is 211,584 scored sites in total. Every patch has equal weight. For an interval, compute a paired difference on each patch and resample 32 patches with replacement within each of the four scrolls. The reported limits are the 2.5th and 97.5th percentiles of 10,000 means with seed 118933. The interval is conditional on these four scrolls. The other masks use the same patches and are secondary comparisons.

| Large disk | Mean normal ↓ | 95th percentile ↓ | Over 3 voxels ↓ | Mean Euclidean ↓ |
|---|---:|---:|---:|---:|
| Harmonic | 1.3563 | 4.0851 | 11.495% | 1.4286 |
| Clamped thin plate | 0.7323 | 2.5610 | 3.085% | 0.7774 |
| Smoothed local CT peak | 1.1020 | 2.8372 | 4.100% | 1.1532 |
| CT slope alone | 0.5405 | 1.8091 | 0.794% | 0.5970 |
| SheetPatch | **0.4223** | **1.3769** | **0.620%** | **0.4899** |

Harmonic and plate fill interpolate geometry. The peak method picks the strongest sample at half-voxel steps up to three voxels on either side of the plate, resolves ties by proximity and smooths the offset. The analytic slope estimate follows intensity changes in a wider stack of profiles. The learned residual improved the slope estimate on 102 of 128 primary patches. The average additional gain was 0.1182 voxels [0.0961, 0.1405]. The Euclidean gain over the thin plate was 0.2875 [0.2386, 0.3374].

### Does one scroll account for the improvement?

| Test scroll | Thin plate | SheetPatch | Lower error | 95% interval for reduction |
|---|---:|---:|---:|---:|
| PHerc0175A | 0.7748 | 0.3939 | 30/32 | [0.2795, 0.4942] |
| PHerc0800 | 0.8949 | 0.4440 | 30/32 | [0.3282, 0.5826] |
| PHerc1218 | 0.6912 | 0.4825 | 25/32 | [0.1079, 0.3264] |
| PHerc1447 | 0.5684 | 0.3689 | 26/32 | [0.1268, 0.2723] |

The average is favorable on all four. On PHerc1218, seven patches got worse and the interval is wide. See the [per-case table](../results/cases.csv) for the complete distribution.

### Other shapes and spacings

| Shape | Paired gain vs plate | 95% interval | Lower error | Proposed / preview / refused |
|---|---:|---:|---:|---:|
| Large disk | 0.3100 | [0.2575, 0.3641] | 111/128 | 125 / 0 / 3 |
| Small disk | 0.0492 | [0.0338, 0.0648] | 94/128 | 126 / 1 / 1 |
| Wavy slit | 0.0577 | [0.0471, 0.0696] | 104/128 | 128 / 0 / 0 |
| Sparse grid | 0.5284 | [0.4447, 0.6153] | 116/128 | 128 / 0 / 0 |

On the sparse grid we sample every tenth node in both axes and hide the central 3 × 3 block. Only 72 observed anchors remain. This approximates the spacing of the W025 mesh without trying to mimic the physical cause of its gaps. The dense chart is retained for measuring error. All methods are scored on the same nine hidden sites. See [all summaries including Euclidean percentiles](../results/summary.json).

## Volume Cartographer

The external baseline is the default `vc::core::util::inpaintSurfaceHoles` algorithm in the [pinned Volume Cartographer source](https://github.com/ScrollPrize/villa/blob/9adb258d71716921549a73e20a0c6a15cc195cf9/volume-cartographer/core/src/InpaintSurface.cpp). This comparison exercises one geometry routine in isolation. Other features of the editor, additional operator input and alternative settings may yield different results. SheetPatch receives CT signal in addition to the shared geometry. The harmonic and thin plate comparisons above show how much a geometry-only method can achieve here.

Each invocation used a fresh process, all known points and the same mask encoded with negative-one triplets. The driver checks the returned count, shape, finite values and exact preservation of anchors. The original code and default solver settings were used throughout. A separate download and rebuild reproduced every node error on all 128 sparse patches.

The routine completed all 512 cases. The table shows the mean absolute error along the reference normal, the paired reduction with its 95% patch bootstrap interval and the number of patches with lower normal error. The last two columns give the mean Euclidean distance. All errors and differences are in scan voxels.

| Mask | VC normal | SheetPatch normal | Gain [95% interval] | Reduction | Wins | VC distance | SheetPatch distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Large disk | 1.3094 | 0.4223 | 0.8871 [0.8043, 0.9717] | 67.7% | 127/128 | 1.3781 | 0.4899 |
| Small disk | 0.5516 | 0.2193 | 0.3324 [0.2954, 0.3707] | 60.3% | 124/128 | 0.5730 | 0.2349 |
| Wavy slit | 0.6506 | 0.2342 | 0.4165 [0.3821, 0.4505] | 64.0% | 127/128 | 0.6827 | 0.2530 |
| Sparse grid | 1.3696 | 0.5640 | 0.8055 [0.6837, 0.9311] | 58.8% | 121/128 | 1.4495 | 0.7336 |

[Individual external results](../results/vs-vc.csv) · [Paired summaries](../results/vs-vc.json) · [Bridge and build instructions](reproduce.md#volume-cartographer)

## Failure cases

Volume Cartographer gave a lower normal error than SheetPatch on PHerc0175A-024, the only such patch on the large disk (0.954 vs 1.096 voxels). The following analysis uses the stronger thin plate baseline.

The largest increases in primary error were on PHerc1218-021 (+0.250), PHerc1447-029 (+0.213), PHerc1218-005 (+0.164), PHerc0800-020 (+0.159) and PHerc1447-024 (+0.108). The worst case passed export checks. Both the analytic slope estimate (0.958) and the learned estimate (0.918) were worse here than the plate (0.668). Its learned 95th percentile was 3.144 voxels. A plausible intensity ridge can lie away from the reference.

![Largest loss. Two profiles depart from the ATLAS path in the hidden disk.](worst.png)

[Inspect the regression through the stack](https://sheetpatch.beacon.host/worst.html)

A low error cannot guarantee a usable surface either. The large disk safeguards refused PHerc1218-020, PHerc1447-002 and PHerc1447-014 due to a fold across a cell boundary. Each had a lower average normal error than the plate. Their raw predictions are included in the main score. Restricting to the 125 proposals gives a gain of 0.3111 voxels.

The comparison to the thin plate found zero orientation reversals on the 223,744 disk-adjacent chart cells. Against the reference, the proposed mesh had 21 reversed cells versus 16 for the plate. Each cell is counted once when either oriented triangle has a nonpositive dot product with its reference. There were also nine cells with opposing triangle orientations within the reference itself. This last diagnostic uses a different comparison. None of the primary corrections exceeded 11 voxels in absolute normal displacement. These tests are local and cannot establish global topology.

The support rule compares median central and rim signal peaks after smoothing near the proposed sheet. A ratio below 0.8 or insufficient surrounding contrast suppresses geometry export. This is a heuristic. The error head and spread across transforms are further indicators for review. Their values are not guarantees or calibrated probabilities.

## Example selection

The plotted change is plate error minus learned error. Sort ascending with manifest order for ties. The first, 65th and last cases give the largest regression, upper middle and largest gain. The same rule selects the 17th case within each scroll. Every figure uses common pixel limits across methods. The colored section lines are intersections with a shared scan plane. The example of the largest gain follows.

![Largest gain on PHerc0800-025, with the same section and texture scales across methods.](best.png)

[Middle of all patches](middle.png) · [Best interactive](https://sheetpatch.beacon.host/best.html) · [Middle interactive](https://sheetpatch.beacon.host/middle.html)

| Within-scroll middle | Plate → SheetPatch | Static | Interactive |
|---|---:|---|---|
| PHerc0175A-028 | 0.618 → 0.317 | [Figure](PHerc0175A.png) | [Viewer](https://sheetpatch.beacon.host/PHerc0175A.html) |
| PHerc0800-015 | 0.675 → 0.246 | [Figure](PHerc0800.png) | [Viewer](https://sheetpatch.beacon.host/PHerc0800.html) |
| PHerc1218-026 | 0.423 → 0.308 | [Figure](PHerc1218.png) | [Viewer](https://sheetpatch.beacon.host/PHerc1218.html) |
| PHerc1447-008 | 0.651 → 0.479 | [Figure](PHerc1447.png) | [Viewer](https://sheetpatch.beacon.host/PHerc1447.html) |

## Timing and interpretation

The mean measured CPU time for chart construction through learned inference on the primary disk was 255 ms per patch, including eight transforms. The same timer averaged 564 ms on the coarse test. These are observations from a shared machine. They exclude file I/O, eligibility checks, figure rendering, process startup and subsequent export checks. The external executable runs under different conditions. No speed ratio is inferred.

The study concerns local interpolation on an existing chart. It cannot establish whether a layer is physically continuous, whether an operator would accept more proposals, or whether an ink model would recover more text. A practical next test is blinded review of real edits by annotators, recording rejection reasons, time per correction and changes to downstream surface samples.

[Data attribution, modifications and licenses](../NOTICE.md) · [Code and usage](../README.md)
