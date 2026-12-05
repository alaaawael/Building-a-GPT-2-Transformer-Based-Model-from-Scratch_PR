# GPT-2 from Scratch: Text Generation with TinyStories

A GPT-2 style transformer written from scratch in PyTorch, trained on TinyStories, generating coherent short stories at roughly 25.4 test perplexity.

<!-- Optional: add a screenshot of the training curves here, e.g. ![Training curves](docs/training_curves.png) -->

## Project overview

This repository contains a from-scratch implementation of a GPT-2 style decoder-only transformer: positional encoding, multi-head self-attention, and stacked transformer decoder layers, all written directly in PyTorch rather than pulled from a pretrained library. The model is trained on TinyStories, a dataset of simple children's stories, and learns to continue a prompt into a short, coherent story.

The point of the project was to build the architecture by hand and see each part work: what attention actually does, how the loss and perplexity move during training, and what it takes to generate text that does not fall apart after one sentence.

## Architecture

| Component | Value |
| --- | --- |
| Layers | 6 transformer decoder layers |
| Attention heads | 8 |
| Embedding dimension | 512 |
| Feed-forward dimension | 2048 |
| Max sequence length | 256 |
| Vocabulary | 50,257 (GPT-2 tokenizer) |
| Positional encoding | Learned sinusoidal-style encoding implemented in `PositionalEncoding` |

## Dataset

TinyStories (`roneneldan/TinyStories` from Hugging Face), split 70% train / 20% validation / 10% test, up to 270,000 samples:

- Train: about 189,000 stories
- Validation: about 54,000 stories
- Test: about 27,000 stories

## Training

- Optimiser: AdamW, learning rate 2e-4 with a 500 step warmup
- Up to 10 epochs with early stopping (patience 3)
- Mixed precision and gradient accumulation
- Evaluation on held-out perplexity each epoch
- The best checkpoint is saved to `gpt2_best_model.pt` together with its config

## Project structure

```
.
├── PR_SourceCode.py                  # model, dataset, training, evaluation and generation
├── README.md
├── requirements.txt
├── Building a GPT 2.pdf              # project report
├── MODEL_WEIGHTS.md                  # link to the trained weights
├── generated_texts_complete.json     # sample generations from the trained model
└── docs/                             # plots and reports (optional)
```

## Setup

```bash
git clone https://github.com/alaaawael/Building-a-GPT-2-Transformer-Based-Model-from-Scratch_PR.git
cd Building-a-GPT-2-Transformer-Based-Model-from-Scratch_PR

python -m venv venv
# Windows: venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install torch transformers datasets matplotlib tqdm
```

A CUDA-capable GPU is strongly recommended. CPU training works but is much slower.

## Running

### Local machine

```bash
python PR_SourceCode.py
```

That single script downloads and preprocesses TinyStories, trains the model, evaluates perplexity on the test split, and generates sample stories for a few prompts.

To load the trained model and generate text yourself:

```python
import torch
from transformers import GPT2Tokenizer
from PR_SourceCode import GPT2Model, generate_text

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token

model = GPT2Model(
    vocab_size=50257, d_model=512, num_heads=8,
    num_layers=6, d_ff=2048, max_seq_length=256,
)
checkpoint = torch.load('gpt2_best_model.pt', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)

print(generate_text(model, tokenizer, prompt="Once upon a time", max_length=100, device=device))
```

### Google Colab

1. Open a new notebook at [Google Colab](https://colab.research.google.com) and set `Runtime > Change runtime type > GPU`.
2. Install the dependencies:
   ```python
   !pip install torch transformers datasets matplotlib tqdm
   ```
3. Upload `PR_SourceCode.py` and run it:
   ```python
   from google.colab import files
   files.upload()
   !python PR_SourceCode.py
   ```

## Trained weights

The trained checkpoint (`gpt2_best_model.pt`) is too large for the repository and is hosted externally. The download link is in [MODEL_WEIGHTS.md](MODEL_WEIGHTS.md). Place the file in the project root before running generation, or retrain with `PR_SourceCode.py` to produce a new one.

## Results

| Metric | Value |
| --- | --- |
| Test perplexity | ~25.4 |
| Training epochs (early stopped) | under 10 |

Sample generations from the trained model:

> **Prompt:** Once upon a time
> **Output:** Once upon a time, there was a little boy named Tim who loved to explore the forest. One day, he found a shiny stone that glowed brightly...

> **Prompt:** In a magical forest
> **Output:** In a magical forest, a rabbit named Bella hopped through glowing flowers. She found a hidden cave with sparkling crystals...

## Troubleshooting

- **CUDA out of memory:** lower `batch_size` in the config, or raise `accum_steps` to keep the effective batch size.
- **Dataset download fails:** the script needs internet access for the Hugging Face `datasets` library.
- **Tokenizer errors:** confirm `GPT2Tokenizer.from_pretrained('gpt2')` can reach the Hub, and that `pad_token` is set to `eos_token`.
- **Very slow training:** you are probably on CPU. Check `torch.cuda.is_available()`.

## What I learned

- How multi-head self-attention and causal masking fit together, by writing them instead of importing them.
- Why perplexity is a better progress signal than loss alone for a language model.
- What warmup, gradient accumulation and early stopping actually change during training.
- How much of generation quality comes from the sampling settings (temperature, top-k, top-p) rather than the weights.

## What is next

- Train a larger variant and compare perplexity against this baseline.
- Add a small script that serves the model behind an API for interactive prompting.
- Add a unit test that checks the model's output shape for a fixed input.
- Publish the weights with a proper model card.

## Contact

Open an issue in this repository.
