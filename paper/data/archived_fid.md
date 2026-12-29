# MeanFlow and Bellman FID-50k

Lower is better. Each long-run table uses its own matched release and evaluation protocol.

## CIFAR-10 • Zhu Yu 100k release

| Checkpoint | Step | NFE 1 | NFE 2 | NFE 4 | NFE 6 | NFE 10 |
| --- | --- | --- | --- | --- | --- | --- |
| Release EMA | 0 | 6.3432 | 3.6752 | 3.2457 | 3.3338 | 3.6129 |
| vel_lr1e-6_w0p1 | 6000 | 5.9530 | 3.3066 | 2.8128 | 2.8379 | 3.0170 |
| vel_lr3e-6_w1 | 6000 | 5.9884 | 3.2683 | 2.7651 | 2.8006 | 2.9783 |
| vel_lr1e-6_w0p1 | 12000 | 5.8452 | 3.1264 | 2.5733 | 2.5684 | 2.6893 |
| vel_lr3e-6_w1 | 12000 | 5.9694 | 3.1022 | 2.5244 | 2.5250 | 2.6455 |
| vel_lr1e-6_w0p1 | 24000 | 5.9732 | 3.0644 | 2.4409 | 2.4060 | 2.4699 |
| vel_lr3e-6_w1 | 24000 | 6.2787 | 3.0894 | 2.4079 | 2.3586 | 2.4112 |

## ImageNet-256 • Zhu Yu SiT-B/2

| Checkpoint | Step | NFE 1 | NFE 2 | NFE 4 | NFE 6 | NFE 10 |
| --- | --- | --- | --- | --- | --- | --- |
| Release EMA | 0 | 6.1228 | 5.3041 | 5.4814 | 5.5713 | 5.6694 |
| bf_lr3e-6_w0p1 | 6000 | 6.1159 | 5.1891 | 5.3719 | 5.4659 | 5.5380 |
| bf_lr5e-7_w0p3 | 6000 | 6.0989 | 5.2607 | 5.4294 | 5.5296 | 5.5883 |
| bf_lr3e-6_w0p1 | 12000 | 6.2030 | 5.0941 | 5.2770 | 5.3596 | 5.4435 |
| bf_lr5e-7_w0p3 | 12000 | 6.1326 | 5.2000 | 5.3485 | 5.4463 | 5.5291 |
| bf_lr3e-6_w0p1 | 24000 | 6.2658 | 5.0253 | 5.1917 | 5.2848 | 5.3590 |
| bf_lr5e-7_w0p3 | 24000 | 6.2417 | 5.1352 | 5.2612 | 5.3322 | 5.4159 |

## CIFAR-10 samplers • authors’ v1 EMA / 400-step Bellman EMA, seed 20261202

| NFE | Uniform | Endpoint CoTJ | Original marginal CoTJ | Revised marginal CoTJ |
| --- | --- | --- | --- | --- |
| 1 | 2.8078 / 2.8044 | 2.8078 / 2.8044 | 2.8078 / 2.8044 | 2.8078 / 2.8044 |
| 2 | 2.8621 / 2.8260 | 4.1538 / 4.1466 | 2.8230 / 2.8199 | 2.8230 / 2.8199 |
| 4 | 5.0982 / 5.0770 | 4.6337 / 4.5879 | 5.7797 / 5.7614 | 2.6535 / 2.6515 |
| 6 | 4.9360 / 4.9117 | 3.7327 / 3.6956 | 2.5853 / 2.5481 | 2.5853 / 2.5481 |
| 8 | 4.3124 / 4.2792 | Unmeasured | 2.5692 / 2.5351 | 2.4907 / 2.4765 |
| 10 | 3.9181 / 3.8761 | 3.3014 / 3.2525 | 2.5442 / 2.5065 | 2.5442 / 2.5065 |

The authors’ CIFAR-10 weights already score below the paper’s one-step FID of 2.92. NFE 8 and NFE 1 are distinct comparisons. The B/2 paper reference is 6.17 at one NFE. Zhu Yu’s releases are independent reproductions. [MeanFlow, Tables 2 and 3](https://arxiv.org/pdf/2505.13447)

## October 31 • B/2, NFE 1

| Objective | FID |
| --- | --- |
| Release EMA | 6.1044 |
| teacher_hinge_state_lr1e-5_w0.3 | 6.1213 |
| teacher_hinge_velocity_lr1e-5_w0.3 | 6.1299 |

October’s one-sided hinge penalized the student where its absolute error exceeded the teacher’s. The November objective retained the main MeanFlow target and added a squared penalty toward the detached two-hop online prediction. The October single-seed results support a comparison of outcomes. Different hyperparameters and evaluation setups limit causal attribution.
