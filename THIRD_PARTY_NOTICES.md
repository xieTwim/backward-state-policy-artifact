# Third-party materials

The training pipeline uses the [FineWeb-Edu sample-10BT dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) from Hugging Face and the tokenizer from [Mistral-Nemo-Base-2407](https://huggingface.co/mistralai/Mistral-Nemo-Base-2407) by Mistral AI and NVIDIA. Obtain these from their publishers under the applicable terms. Web text can contain personal information. This release excludes source text, tokenized shards, tokenizer files and model checkpoints.

PyTorch, NumPy, PyArrow, Hugging Face Tokenizers, curl, FlashAttention, Triton, NVIDIA Transformer Engine, CUDA and cuDNN are separate dependencies. The included operator tests call external libraries installed by the user. See [the environment guide](ENVIRONMENT.md) for the recorded builds.
