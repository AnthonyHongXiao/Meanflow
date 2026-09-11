# Third-party sources for the Bellman-max branch

This branch is based on Gsunshine/py-meanflow, commit
`1f6d72d94247c8fdeb89489acca1a8007a6baf6c`.
The upstream repository's CC BY-NC-SA 4.0 license remains in `LICENSE`;
existing per-file NVIDIA/Meta notices are retained.

The current relaxation follows the user's specified two-segment velocity-error
maximum and uses the linear-hinge layout of
[ShortDF/functions/losses.py](https://github.com/UnicomAI/ShortDF/blob/main/functions/losses.py).
It does not copy ShortDF's complete DDIM/EMA/delayed-model algorithm.

The pretrained checkpoint is downloaded at runtime from the link published in
[the upstream MeanFlow demo](https://github.com/Gsunshine/py-meanflow/blob/main/meanflow/demo.ipynb).
Checkpoints, CIFAR-10 data and trained outputs are not distributed in this branch.
