# Publishing the models and dataset on Hugging Face

This uploads two model repositories and one dataset repository to your Hugging Face account:

- `<username>/riskengine-lstm-hybrid`: LSTM hybrid weights, with a model card showing the out-of-sample results
- `<username>/riskengine-patchtst-hybrid`: PatchTST hybrid weights, with a model card
- `<username>/riskengine-etf-volatility`: the price snapshot and every model's daily forecasts, with a dataset card

## Steps

1. **Create an account** at https://huggingface.co/join (free). Your username is the `<username>` above.
2. **Create a token** at https://huggingface.co/settings/tokens. Choose **New token → Write**, name it `riskengine`, and copy it. Treat it like a password: never commit it or paste it into chat.
3. **Log in on your computer** from the repository folder:
   ```bash
   pip install -e ".[ml]"
   hf auth login
   ```
   Paste the token when asked. It is stored in `~/.cache/huggingface`, not in the repository.
4. **Upload**:
   ```bash
   python -m riskengine.ml.hub <username>
   ```
   This prints the three URLs. Add `--models lstm lstm_hybrid patchtst patchtst_hybrid` to upload all four networks, or `--private` to keep them hidden while you check them.
5. **Check the pages.** Open each URL and confirm the model card table and the dataset preview look right.
6. **Link them.** Send the username to Claude, or replace `<username>` in the README badges yourself.

## Loading a published model

```python
from riskengine.ml.models import LSTMVolatility
model = LSTMVolatility.from_pretrained("<username>/riskengine-lstm-hybrid")
```

`preprocessing.json` in the same repository holds the feature order and the standardization statistics the model expects.
