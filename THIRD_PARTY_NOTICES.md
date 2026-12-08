# Third-party notices

This repository derives its MeanFlow objective and training structure from
[zhuyu-cs/MeanFlow](https://github.com/zhuyu-cs/MeanFlow). The repository-level
upstream MIT license is reproduced in `LICENSE`.

`meanflow/unet.py` is NVIDIA-derived EDM model code. Its source header states
Creative Commons Attribution-NonCommercial-ShareAlike 4.0; that header and
those restrictions remain in force.

The Bellman 2.0 construction follows the three-model shortest-path relaxation
in [ShortDF](https://github.com/UnicomAI/ShortDF), specifically the public
`functions/losses.py` design archived during the study at commit
`a410b474dfed8ce2396f474889446ad9672b296f`. Bellman 1.0 and Bellman 3.0 are
experimental MeanFlow adaptations described in this repository.

The generated CIFAR-10 samples are model outputs retained for comparison; the
CIFAR-10 source images are not redistributed here. This notice is a provenance
record, not legal advice.

The November reproduction launcher downloads upstream Gsunshine and Snap Research
code at pinned revisions. Their own license files apply to those checkouts. The
weight manifest records the original distribution locations and SHA-256 values.
The small ImageNet SiT and LMDB adapters retain the Zhu Yu MIT provenance.
