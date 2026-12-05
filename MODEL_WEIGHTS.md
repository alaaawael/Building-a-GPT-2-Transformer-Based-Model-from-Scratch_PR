# Trained model weights

The trained checkpoint (`gpt2_best_model.pt`, about 500 MB) is hosted outside the repository.

**Download:** https://drive.google.com/file/d/1j4K1ZF3INTnNo83hvYzDsRNKg6yNKnOl/view?usp=sharing

## How to use it

1. Download the file and place it in the project root, next to `PR_SourceCode.py`.
2. Load it as shown in the README:

```python
checkpoint = torch.load('gpt2_best_model.pt', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
```

The checkpoint stores both the state dict and the config used during training (6 layers, 8 heads, 512 embedding dimension, feed-forward 2048, max sequence length 256).

## If the link stops working

Retrain with `python PR_SourceCode.py`. It downloads TinyStories, trains for up to 10 epochs with early stopping, and writes a fresh `gpt2_best_model.pt`.
