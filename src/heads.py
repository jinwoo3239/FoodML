import torch
from torch import nn


class PredictionHead(nn.Module):

    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dims=None,
        dropout=0.1
    ):
        super().__init__()

        hidden_dims = hidden_dims or []

        layers = []
        current_dim = input_dim

        for hidden_dim in hidden_dims:

            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])

            current_dim = hidden_dim

        layers.append(
            nn.Linear(current_dim, output_dim)
        )

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)