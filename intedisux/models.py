"""Time series classifiers. Input shape is (batch, length); output is class logits.

To add a model: write a class and register it in MODELS.
"""
import torch
from torch import nn


def _conv_block(in_channels, out_channels, kernel_size):
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size, padding="same"),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
    )


class CNN(nn.Module):
    """Conv blocks + global average pooling (architecture of the LIMESegment repository)."""

    def __init__(self, length, n_classes, channels=64, kernel_size=3, n_layers=3):
        super().__init__()
        blocks = [_conv_block(1 if i == 0 else channels, channels, kernel_size) for i in range(n_layers)]
        self.features = nn.Sequential(*blocks)
        self.head = nn.Linear(channels, n_classes)

    def forward(self, x):
        h = self.features(x.unsqueeze(1))
        return self.head(h.mean(dim=-1))


class LSTMFCN(nn.Module):
    """LSTM branch + fully convolutional branch (Karim et al.)."""

    def __init__(self, length, n_classes, lstm_cells=8, lstm_dropout=0.8, dimension_shuffle=True):
        super().__init__()
        self.dimension_shuffle = dimension_shuffle
        self.lstm = nn.LSTM(length if dimension_shuffle else 1, lstm_cells, batch_first=True)
        self.dropout = nn.Dropout(lstm_dropout)
        self.fcn = nn.Sequential(_conv_block(1, 128, 8), _conv_block(128, 256, 5), _conv_block(256, 128, 3))
        self.head = nn.Linear(lstm_cells + 128, n_classes)

    def forward(self, x):
        # Dimension shuffle: the LSTM sees one time step with `length` features.
        seq = x.unsqueeze(1) if self.dimension_shuffle else x.unsqueeze(2)
        out, _ = self.lstm(seq)
        lstm_features = self.dropout(out[:, -1])
        conv_features = self.fcn(x.unsqueeze(1)).mean(dim=-1)
        return self.head(torch.cat([lstm_features, conv_features], dim=1))


MODELS = {"cnn": CNN, "lstmfcn": LSTMFCN}


def build_model(cfg, name, length, n_classes):
    return MODELS[name](length, n_classes, **cfg["model_params"].get(name, {}))


@torch.no_grad()
def predict_proba(model, x, device, batch_size=256):
    """Softmax probabilities for a numpy array of shape (batch, length)."""
    model.eval()
    x = torch.as_tensor(x, dtype=torch.float32)
    probs = [torch.softmax(model(x[i:i + batch_size].to(device)), dim=1).cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(probs).numpy()
