<div align="center">

<h1>Backward-State Policy</h1>
<h3>Is Part of the Learning Algorithm</h3>

<p>
  <strong>Shuxiao Xie</strong><sup>*</sup> &middot;
  <strong>Shuyang Xie</strong><sup>*</sup> &middot;
  <strong>Dezhi Ran</strong><sup>&dagger;</sup> &middot;
  <strong>Wei Yang</strong> &middot;
  <strong>Tao Xie</strong><sup>&dagger;</sup>
</p>

<p>
  <a href="https://openreview.net/forum?id=EPzOeblnEh"><img src="https://img.shields.io/badge/ICLR-2027-2171B5?style=flat&logo=bookstack&logoColor=white" alt="ICLR 2027"></a>
  <a href="https://arxiv.org/abs/2609.39813"><img src="https://img.shields.io/badge/arXiv-2609.39813-C45B33?style=flat&logo=arxiv&logoColor=white" alt="arXiv:2609.39813"></a>
  <a href="https://github.com/xieTwim/backward-state-policy-artifact/actions/workflows/verify.yml"><img src="https://github.com/xieTwim/backward-state-policy-artifact/actions/workflows/verify.yml/badge.svg" alt="Verify"></a>
  <a href="CITATION.cff"><img src="https://img.shields.io/badge/Citation-BibTeX-5698CE?style=flat&logo=academia&logoColor=white" alt="Citation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-268A7E?style=flat&logo=opensourceinitiative&logoColor=white" alt="License: MIT"></a>
</p>

<p>
  <img src="assets/overview.png" alt="Forward-backward coupling in low-precision attention versus conflicting gradient reads in normalization." width="96%">
</p>

<p><em>Reusing a forward random rounding in attention backward couples its error to the returning gradient and flips 390M FP8 training between failure and stability (<strong>A</strong>); when a rounded normalization output feeds a linear layer, the gain and weight gradients demand different versions of the same tensor (<strong>B</strong>).</em></p>

</div>

---

When the forward pass rounds a tensor, which version should backpropagation read? In 390M-parameter FP8 attention experiments, reusing the forward random rounding causes training to fail, whereas an independent draw from the same distribution trains stably. In normalization, policies that reach comparable or lower validation loss learn systematically different gains. This artifact provides the exact rational examples, declared-policy checker, prospective operator tests, training recipes and numerical summaries for the ICLR 2027 camera-ready paper.

## Verify a clean checkout

Run from the repository root with Python 3.10 or later. The default verification suite uses only the Python standard library, works offline and requires no GPU.

```sh
python3 verify.py
python3 -I -B -S verify.py --control
```

The first command verifies the complete file inventory, [SHA256 digests](SHA256SUMS), banner integrity, hygiene rules and Python sources. It reruns all exact rational examples, reconstructs every summary table and exercises the training probes and command-line interfaces. The second command also runs deliberate negative controls checking that a checksum mismatch, a numerical change and a hygiene violation are each rejected. Temporary outputs stay outside the checkout.

## Trace a result

| Directory | Contents |
|---|---|
| [operators](operators/README.md) | Exact rational arithmetic, the policy checker and prospective tests on checkpointing, log-softmax and FP8 attention |
| [results](results/README.md) | Losses, confidence intervals, probe statistics, timing measurements and the compute census |
| [training](training/README.md) | Data preparation, training launchers, model variants and frozen-checkpoint probes |

[Experiment guide](EXPERIMENTS.md) maps each paper section and appendix to its code and summaries. [Environment details](ENVIRONMENT.md) record the software builds and data preparation steps. Offline verification checks the released measurements and exact derivations; fresh training and timing require separate hardware and datasets. Apart from the overview banner above, the release omits checkpoints, corpora, full training logs and paper figure scripts.

## Citation

```bibtex
@inproceedings{xie2027backward,
  title     = {Backward-State Policy Is Part of the Learning Algorithm},
  author    = {Shuxiao Xie and Shuyang Xie and Dezhi Ran and Wei Yang and Tao Xie},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.39813}
}
```

The authors' code, documentation and overview banner use the [MIT license](LICENSE). Their aggregate numerical summaries use [CC BY 4.0](DATA_LICENSE.md). See [third-party notices](THIRD_PARTY_NOTICES.md) for external datasets and libraries.
