import torch
from huggingface_hub import PyTorchModelHubMixin
from torch import nn
from transformers import PatchTSTConfig, PatchTSTModel


class LSTMVolatility(nn.Module, PyTorchModelHubMixin):
    def __init__(self, n_features, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=num_layers, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 2)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        out, _ = self.lstm(x)
        h = self.dropout(out[:, -1])
        y = self.head(h)
        return y[:, 0], y[:, 1]


class PatchTSTVolatility(nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        n_features,
        sequence_length=60,
        patch_length=10,
        patch_stride=5,
        d_model=32,
        num_heads=4,
        num_layers=2,
        dropout=0.2,
    ):
        super().__init__()
        config = PatchTSTConfig(
            num_input_channels=n_features,
            context_length=sequence_length,
            patch_length=patch_length,
            patch_stride=patch_stride,
            d_model=d_model,
            num_attention_heads=num_heads,
            num_hidden_layers=num_layers,
            ffn_dim=2 * d_model,
            dropout=dropout,
            scaling=None,
        )
        self.backbone = PatchTSTModel(config)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(n_features * d_model, 2)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        hidden = self.backbone(past_values=x).last_hidden_state
        pooled = hidden.mean(dim=2).flatten(start_dim=1)
        y = self.head(self.dropout(pooled))
        return y[:, 0], y[:, 1]


MODELS = {"lstm": LSTMVolatility, "patchtst": PatchTSTVolatility}


def bounded_log_variance(raw, base, bound):
    return base + bound * torch.tanh(raw / bound)


def gaussian_nll(log_var, target):
    return 0.5 * (log_var + target**2 * torch.exp(-log_var)).mean()
