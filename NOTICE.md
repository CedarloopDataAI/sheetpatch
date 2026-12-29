# Credits and scope of use

## Program

The original software, scientific scripts, synthetic example generator and code documentation in this project use the [MIT license](LICENSE). This project was prepared by Cedarloop Data AI with substantial use of an AI coding agent for the algorithm, programming, experiments, figures and writing. The experiments and the examples can be regenerated from the scripts. This is an independent research project.

## Volumes, figures and derived material

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, et al. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. Vesuvius Challenge. 2026.

[Source and attribution](https://github.com/ScrollPrize/open-data#citation) · [AWS Open Data](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

The research scripts fetch selected CT chunks and two gaps from a public PHerc0139 surface. The figures sample, interpolate and rescale CT values, overlay surface geometry and show errors relative to a reference trace. The learned parameters result from training on masked surfaces sampled in those volumes. The CT-derived images, examples, score files and the bundled `sheetpatch/weights.npz` are released for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain attribution, link the license and indicate changes when sharing them. No raw volumes, raw mesh files or ATLAS shards are bundled. Original data retain their own terms.

## Surface references

[ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k), Samir Lerognon (Qualzz20), [dataset card and MIT license notice](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/blob/fabd0c5496d5584a5f4c5783ee60d471198e182f/README.md). The selection manifests refer to patch identifiers and offsets. ATLAS traces supply the surface references for the masked evaluations. The author and data providers have not reviewed or endorsed these proposals.
