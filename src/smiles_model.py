import torch

from torch import nn
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModel

from src.heads import PredictionHead


class SMILESDataset(Dataset):

    def __init__(self, frame, tokenizer, max_length=512):

        self.ids = frame["ID"].tolist()
        self.targets = frame["Target"].tolist()

        self.inputs = tokenizer(
            frame["SMILES"].tolist(),
            padding=False,
            truncation=True,
            max_length=max_length
        )

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):

        return {
            "inputs": {
                key: value[index]
                for key, value in self.inputs.items()
            },
            "target": self.targets[index]
        }


class SMILESCollator:

    def __init__(self, tokenizer, task):

        self.tokenizer = tokenizer
        self.task = task

    def __call__(self, batch):

        inputs = self.tokenizer.pad(
            [sample["inputs"] for sample in batch],
            padding=True,
            return_tensors="pt"
        )

        dtype = (
            torch.float32
            if self.task == "regression"
            else torch.long
        )

        targets = torch.tensor(
            [sample["target"] for sample in batch],
            dtype=dtype
        )

        return inputs, targets


class SMILESModel(nn.Module):

    def __init__(
        self,
        checkpoint,
        output_dim,
        hidden_dims,
        dropout,
        cache_dir,
        model_type
    ):
        super().__init__()

        kwargs = {
            "cache_dir": str(cache_dir)
        }

        if model_type == "molformer":
            kwargs["trust_remote_code"] = True
            kwargs["revision"] = "compat-v4"
            kwargs["deterministic_eval"] = True

        self.encoder = AutoModel.from_pretrained(
            checkpoint,
            **kwargs
        )

        self.model_type = model_type

        self.head = PredictionHead(
            input_dim=self.encoder.config.hidden_size,
            output_dim=output_dim,
            hidden_dims=hidden_dims,
            dropout=dropout
        )

    def forward(self, inputs):

        outputs = self.encoder(**inputs)

        if self.model_type == "molformer":

            embedding = outputs.pooler_output

        else:

            hidden = outputs.last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)

            embedding = (
                (hidden * mask).sum(dim=1)
                / mask.sum(dim=1).clamp(min=1)
            )

        return self.head(embedding)


def load_tokenizer(checkpoint, cache_dir, model_type):

    return AutoTokenizer.from_pretrained(
        checkpoint,
        cache_dir=str(cache_dir),
        trust_remote_code=(model_type == "molformer"),
        revision="compat-v4" if model_type == "molformer" else "main"
    )