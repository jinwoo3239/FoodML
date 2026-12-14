from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from tqdm.auto import tqdm
from src.ft_metrics import evaluate


def get_criterion(task):

    if task == "regression":
        return nn.MSELoss()

    return nn.CrossEntropyLoss()


def run_epoch(
    model,
    loader,
    criterion,
    task,
    device,
    optimizer=None,
    desc="Evaluation"
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_samples = 0

    targets = []
    predictions = []
    probabilities = []

    with torch.set_grad_enabled(training):

        for inputs, y in tqdm(
            loader,
            desc=desc,
            leave=False
        ):

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            y = y.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)

            if task == "regression":

                logits = logits.reshape(-1)
                y = y.float().reshape(-1)

            loss = criterion(logits, y)

            if training:

                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(y)
            total_samples += len(y)

            targets.append(y.detach().cpu().numpy())

            if task == "regression":

                predictions.append(
                    logits.detach().cpu().numpy()
                )

            else:

                prob = torch.softmax(
                    logits.detach(), dim=1
                ).cpu().numpy()

                probabilities.append(prob)
                predictions.append(prob.argmax(axis=1))

    y = np.concatenate(targets)
    pred = np.concatenate(predictions)

    prob = (
        np.concatenate(probabilities)
        if probabilities else None
    )

    scores = evaluate(y, pred, task, prob)

    return total_loss / total_samples, scores, y, pred, prob


def fit_model(
    model,
    train_loader,
    val_loader,
    task,
    trial,
    device,
    selection_metric,
    checkpoint_path
):

    model.to(device)

    criterion = get_criterion(task)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=trial["learning_rate"],
        weight_decay=trial["weight_decay"]
    )

    minimize = selection_metric in [
        "Loss", "MSE", "RMSE", "MAE"
    ]

    best_score = np.inf if minimize else -np.inf
    best_epoch = 0
    patience_count = 0

    history = []

    epochs = tqdm(
        range(1, trial["max_epochs"] + 1),
        desc=trial["head"],
        leave=False
    )

    for epoch in epochs:

        train_loss, train_scores, _, _, _ = run_epoch(
            model,
            train_loader,
            criterion,
            task,
            device,
            optimizer=optimizer,
            desc="Train"
        )

        val_loss, val_scores, _, _, _ = run_epoch(
            model,
            val_loader,
            criterion,
            task,
            device,
            desc="Validation"
        )

        row = {
            "Epoch": epoch,
            "Train_Loss": train_loss,
            "Val_Loss": val_loss,
            **{
                f"Train_{k}": v
                for k, v in train_scores.items()
            },
            **{
                f"Val_{k}": v
                for k, v in val_scores.items()
            }
        }

        history.append(row)

        score = (
            val_loss
            if selection_metric == "Loss"
            else val_scores[selection_metric]
        )

        improved = (
            score < best_score
            if minimize
            else score > best_score
        )

        if improved:

            best_score = score
            best_epoch = epoch
            patience_count = 0

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

        else:

            patience_count += 1

        epochs.set_postfix(
            train_loss=f"{train_loss:.4f}",
            val_loss=f"{val_loss:.4f}",
            best=f"{best_score:.4f}"
        )

        if patience_count >= trial["patience"]:
            break

    return {
        "best_score": float(best_score),
        "best_epoch": best_epoch,
        "history": pd.DataFrame(history)
    }