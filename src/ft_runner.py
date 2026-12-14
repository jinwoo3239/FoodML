import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tqdm.auto import tqdm
from torch.utils.data import DataLoader

from src.seed import set_seed
from src.search import make_search_grid
from src.trainer import fit_model, run_epoch, get_criterion
from src.ft_dataset import load_dataset


def run_neural(dataset, name, config, root, force=False):

    seed = config["seed"]
    settings = config["datasets"][dataset]
    task = settings["task"]
    selection_metric = settings["selection_metric"]

    result_dir = root / config.get("result_root", "results") / dataset / name
    result_dir.mkdir(parents=True, exist_ok=True)

    result_file = result_dir / "metrics.csv"

    if result_file.exists() and not force:
        print(f"{dataset} / {name}: Completed")
        return

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"{dataset} / {name} / {device}")

    train, val, test, _ = load_dataset(dataset)

    checkpoint = config["models"][name]["checkpoint"]
    cache_dir = root / "pretrained" / name
    cache_dir.mkdir(parents=True, exist_ok=True)

    trials = make_search_grid(config)

    if name == "unimol":

        for trial in trials:
            trial["batch_size"] = 4

    if name == "unimol":

        from src.unimol_model import prepare_unimol

        datasets, collator, build_model, valid_frames = prepare_unimol(
            train, val, test, config, dataset, root
        )

        train_set, val_set, test_set = datasets
        train, val, test = valid_frames

    else:

        from src.smiles_model import (
            SMILESDataset,
            SMILESCollator,
            SMILESModel,
            load_tokenizer
        )

        tokenizer = load_tokenizer(
            checkpoint, cache_dir, name
        )

        train_set, val_set, test_set = [
            SMILESDataset(
                frame,
                tokenizer,
                config["training"]["max_length"]
            )
            for frame in [train, val, test]
        ]

        collator = SMILESCollator(tokenizer, task)

        def build_model(trial):

            return SMILESModel(
                checkpoint=checkpoint,
                output_dim=settings["num_classes"],
                hidden_dims=trial["hidden_dims"],
                dropout=trial["dropout"],
                cache_dir=cache_dir,
                model_type=name
            )

    def make_loaders(batch_size):

        generator = torch.Generator()
        generator.manual_seed(seed)

        return (
            DataLoader(
                train_set,
                batch_size=batch_size,
                shuffle=True,
                generator=generator,
                collate_fn=collator,
                num_workers=0
            ),
            DataLoader(
                val_set,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collator,
                num_workers=0
            ),
            DataLoader(
                test_set,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collator,
                num_workers=0
            )
        )

    minimize = selection_metric in [
        "Loss", "RMSE", "MSE", "MAE"
    ]

    best_score = np.inf if minimize else -np.inf
    best_config = None

    best_path = result_dir / "best_model.pt"
    temp_path = result_dir / "trial_model.pt"

    search_results = []

    for trial_id, trial in enumerate(
        tqdm(trials, desc=f"{dataset} / {name}"), 1
    ):

        set_seed(seed)

        train_loader, val_loader, _ = make_loaders(
            trial["batch_size"]
        )

        model = build_model(trial)

        outcome = fit_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            task=task,
            trial=trial,
            device=device,
            selection_metric=selection_metric,
            checkpoint_path=temp_path
        )

        score = outcome["best_score"]

        row = {
            "Trial": trial_id,
            **trial,
            "Best_Epoch": outcome["best_epoch"],
            "Val_Score": score
        }

        search_results.append(row)

        history = outcome["history"].copy()
        history.insert(0, "Trial", trial_id)

        history_path = result_dir / "all_history.csv"

        history.to_csv(
            history_path,
            mode="w" if trial_id == 1 else "a",
            header=(trial_id == 1),
            index=False
        )

        improved = (
            score < best_score
            if minimize
            else score > best_score
        )

        if improved:

            best_score = score

            best_config = {
                **trial,
                "trial": trial_id,
                "best_epoch": outcome["best_epoch"],
                "best_score": score,
                "selection_metric": selection_metric,
                "checkpoint": checkpoint,
                "seed": seed
            }

            temp_path.replace(best_path)

            outcome["history"].to_csv(
                result_dir / "history.csv",
                index=False
            )

            (result_dir / "best_config.json").write_text(
                json.dumps(best_config, indent=2),
                encoding="utf-8"
            )

        elif temp_path.exists():

            temp_path.unlink()

        pd.DataFrame(search_results).to_csv(
            result_dir / "search_results.csv",
            index=False
        )

        del model

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model = build_model(best_config)

    model.load_state_dict(
        torch.load(best_path, map_location="cpu")
    )

    model.to(device)

    _, val_loader, test_loader = make_loaders(
        best_config["batch_size"]
    )

    criterion = get_criterion(task)

    metrics_rows = []
    predictions = []

    for split, frame, loader in [
        ("validation", val, val_loader),
        ("test", test, test_loader)
    ]:

        loss, scores, y, pred, prob = run_epoch(
            model,
            loader,
            criterion,
            task,
            device,
            desc=split
        )

        metrics_rows.append({
            "Dataset": dataset,
            "Model": name,
            "Split": split,
            "Loss": loss,
            **scores
        })

        table = pd.DataFrame({
            "ID": frame["ID"],
            "Split": split,
            "Actual": y,
            "Predicted": pred
        })

        if prob is not None:

            for i in range(prob.shape[1]):
                table[f"Probability_{i}"] = prob[:, i]

        predictions.append(table)

    pd.concat(
        predictions,
        ignore_index=True
    ).to_csv(
        result_dir / "predictions.csv",
        index=False
    )

    pd.DataFrame(metrics_rows).to_csv(
        result_file,
        index=False
    )

    print(pd.DataFrame(metrics_rows))