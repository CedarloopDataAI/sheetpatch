# Restoring holes in papyrus surface charts

Study plan recorded on 27 December 2026 before evaluating the held-out scrolls.

The task is to recover missing coordinates of a single sheet represented as a regular XYZ surface grid, with a co-registered CT scan and observed surface anchors on all sides. We study **missing mesh samples inside an otherwise intact patch**. A large tear in the actual papyrus and a spurious bridge to a second sheet are outside the task. The output is a proposed surface and a separate change mask. A user needs to check the proposal before accepting it.

## Split and reference

The [ATLAS 15k traces](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) are reference geometry. Shapes that match them better will have lower error. These traces are approximate. Agreement with them does not prove that the inferred surface follows the physical papyrus perfectly or that it contains readable ink.

Use the first valid patches in stable digest order after dropping every patch marked ineligible for the 3D Ink prize. Take an 81 by 81 block nearest the middle where all samples exist. Extract CT bounds from the external ring outside every hidden mask. Known sites are fixed exactly, including their depth. Remove all three coordinates of the hidden samples before making predictions.

- 200 development patches across ten scrolls provide fitting material.
- 40 patches from PHerc0009B and PHerc0125 support model selection and parameter choice.
- Hold out all traces from PHerc0175A, PHerc0800, PHerc1218 and PHerc1447 until the methods are fixed. Evaluate 32 patches from each. Leave all failures in the scored set. Record any unavailable inputs, and do not replace individual difficult cases.

The planned masks are a disk of radius 23 nodes (primary), a disk of radius 10 nodes, and an oblique wavy strip. Keep the masks fixed across methods. The primary mask removes 1,653 coordinates per patch, with the grid spacing near two CT voxels. A separate example on a real incomplete chart should show the intended workflow. Such a gap has no reference labels and cannot supply quantitative evidence.

## Measurements

Compare direct harmonic interpolation, the clamped discrete thin plate, a simple local CT intensity profile approach, and the proposed method. The primary comparison uses the thin plate. Report mean absolute point-to-reference-tangent-plane distance in CT voxels, the 95th percentile of that error across nodes and the fraction beyond three voxels. Measure Euclidean error too, since motion along a curved surface can escape the normal metric. Include pointwise paired differences aggregated per patch and per scroll, the number of patches improved, a timing estimate and the largest regressions. Summarize across the same masks and the same patches. Where intervals are supplied, treat the patch as the sampling unit, stratified by scroll. Intervals do not imply generalization to new scrolls.

Show the same CT region under both surfaces, alongside the reference, at typical, poor and successful examples chosen by a stated rule. Count flipped cells and flag large displacements. Document all tuning separately from the held-out measurements.

## Data terms

ATLAS 15k, Samir Lerognon, MIT. CT used for this open research project comes from Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone et al., *Vesuvius Challenge - CT Scans of Herculaneum Papyri*, Vesuvius Challenge, 2026. [Scans and derived views](https://github.com/ScrollPrize/open-data#citation) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Source code will be released separately under MIT. This project uses AI assistance for development, experiments and writing.
