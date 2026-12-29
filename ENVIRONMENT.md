# Environment

## CPU verification

Use Python 3.10 or later. Run `python3 -I -B -S verify.py` from a clean checkout. This disables site packages and bytecode writes. Only the Python standard library is needed.

For the optional checkpoint and log-softmax experiments, install [the CPU requirements](requirements-cpu.txt) in an environment outside the checkout. The recorded statistical runs used PyTorch 2.14.0. The probe self-tests also exercise autograd when PyTorch is installed and site packages are enabled.

## Recorded GPU builds

The experiments used NVIDIA H20 GPUs. Training used one Linux node with eight GPUs, except for the four-GPU TE forks. The direct operator and checkpoint probes can run on one GPU. Dense attention emulation needs substantial device memory.

| Build | PyTorch | Transformer Engine (TE) | cuDNN | Experiments |
|---|---|---|---|---|
| Earlier | 2.11.0+cu128 | 2.10.0+769ed778 | 9.16 | Original FP8 comparisons and 1.5B parent runs |
| cu129 | 2.13.0+cu129 | 2.13.0+28777046 | Unrecorded | Six-bit store and original seed-2 BF16 20k reference |
| cu130 | 2.13.0+cu130 | 2.13.0+28777046 | 9.20 | Newer attention repeats, TE forks, correction and copy tests, direct FP8 operator, five-bit store and continuations |

Match CUDA, PyTorch, TE with its PyTorch extension, FlashAttention 2.8.3, NumPy and Triton to the experiment. The code uses version-sensitive TE and FlashAttention interfaces. A different build or device can change the selected kernel, timing and training outcome.

## Prepare FineWeb-Edu

This step downloads data. Install `curl`, `numpy`, `pyarrow` and `tokenizers`. Obtain `tokenizer.json` from [Mistral-Nemo-Base-2407](https://huggingface.co/mistralai/Mistral-Nemo-Base-2407). Set `TOKENIZER_JSON` to its absolute local path and `WORK` to a new absolute directory outside the checkout. Run from the repository root in Bash.

```bash
export DATA_ROOT="$WORK/data/fineweb_edu_10bt"
export TOKENIZER_JSON
python3 -B -c 'import hashlib, os, pathlib; p = pathlib.Path(os.environ["TOKENIZER_JSON"]); assert hashlib.md5(p.read_bytes()).hexdigest() == "88a6e1962e1802221b8644408db43609"'
python3 -B training/prep_fineweb_edu.py download
python3 -B training/prep_fineweb_edu.py tokenize 0,1,2,3,4,5,6,7,8,9,10,11,12,13
python3 -B training/prep_fineweb_edu.py check
```

The downloader checks the byte sizes of 14 [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) sample-10BT shards. The tokenizer has 131,072 entries and adds one beginning-of-sequence token (ID 1) with no appended end-of-document token. The first 5,000 documents of shard 13 form the validation split. Check that `train_000.bin` through `train_013.bin` and `val.bin` under `$DATA_ROOT/nemo` each have metadata and report `True` for the uint32 size check. The download uses the upstream main branch, so check for data changes before comparing results.
