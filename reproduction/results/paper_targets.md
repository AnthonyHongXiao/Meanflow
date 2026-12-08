# ImageNet-256 comparison with MeanFlow Table 2

FID-50K, lower is better. Published values and archived measurements are labeled in each column. The new study uses the uniform sampler at every NFE.

| MeanFlow model | NFE | Paper FID | Checkpoint for local comparison | Archived uniform release FID | Archived margin vs paper | New Arm 1 FID |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| B/2 | 1 | 6.17 | Zhu Yu | 6.1228 | −0.0472 | 6.1159 at 6k |
| M/2 | 1 | 5.01 | No matching weight identified | — | — | Outside this run |
| L/2 | 1 | 3.84 | Zhu Yu | 3.9631 | +0.1231 | Pending |
| XL/2 | 1 | 3.43 | Snap MeanFlow-XL/2-cfg | 3.6005 | +0.1705 | Pending |
| XL/2 | 2 | 2.93 | Snap MeanFlow-XL/2-cfg | 2.5850 | −0.3450 | Pending |
| XL/2+ | 2 | 2.20 | No matching weight identified | — | — | Outside this run |

Snap reports 3.47 and 2.46 for the same released checkpoint at NFE 1 and 2. The archived independent seed range beginning at 220,000 yielded 3.6085 and 2.5334. The previous Snap readout and Zhu L/2 hinge objective are separate experiments. The new Arm 1 cells require end-to-end Bellman post-training.

The paper's other Table 2 rows give published benchmarks. The full table and evaluation definitions are in [the primary paper](https://arxiv.org/pdf/2505.13447#page=9). [Zhu Yu release](https://github.com/zhuyu-cs/MeanFlow) · [Snap release](https://github.com/snap-research/alphaflow)

## CIFAR-10 Table 3 follow-up

The paper's MeanFlow row is 2.92 FID at NFE 1 for the original JAX experiment. Our archived evaluation of the authors’ PyTorch v1 EMA1 gives 2.8286. The new Table 3 continuation rows will come from the CIFAR-10 ablation. NFE 2 and 4 are additional results from the same study.

| Archived optimizer steps | MeanFlow-only | Bellman (lambda=0.1) | Bellman (lambda=1) |
| ---: | ---: | ---: | ---: |
| 400 | 2.8280 | 2.8283 | 2.8284 |
| 1,200 | 2.8518 | 2.8532 | 2.8605 |
| 3,000 | 3.0064 | 3.0094 | 3.0369 |

The short matched experiment used the Gsunshine authors’ EMA1, LR 1e−6, batch 64, training seed 11 and evaluation seed 0. The three (lambda) values share the same MeanFlow loss and uniform one-step evaluation. The archived raw data below are the published basis for the short-run figure. [CIFAR-10 results CSV](archived_cifar_short.csv)
