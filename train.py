import argparse
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["ODT", "MultiTaste", "Sweet"]
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "chemberta_mlm",
            "chemberta_mtr",
            "molformer",
            "unimol",
            "tabpfn",
            "tabpfn_ft"
        ]
    )

    # DESCRIPTOR_EXTENSION_V2
    parser.add_argument("--descriptor", default=None)

    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")

    args = parser.parse_args()

    config = yaml.safe_load(
        (ROOT / "config.yaml").read_text(encoding="utf-8")
    )

    if args.smoke_test:

        config["result_root"] = "results/smoke_test"

        config["training"].update({
            "learning_rates": [0.00003],
            "max_epochs": 1,
            "patience": 1,
            "batch_size": 32,
            "dropout": [0.0]
        })

        config["heads"] = {
            "H1": []
        }

        config["tabpfn_ft"].update({
            "learning_rates": [0.00003],
            "weight_decays": [0.01],
            "max_epochs": 1,
            "patience": 1
        })

        print("Smoke test: 1 trial, 1 epoch")

    if args.model in ["tabpfn", "tabpfn_ft"]:

        from src.tabpfn_model import run_tabpfn

        run_tabpfn(
            dataset=args.dataset,
            name=args.model,
            config=config,
            root=ROOT,
            force=args.force,
            descriptor=args.descriptor
        )

    else:

        from src.ft_runner import run_neural

        run_neural(
            dataset=args.dataset,
            name=args.model,
            config=config,
            root=ROOT,
            force=args.force
        )


if __name__ == "__main__":
    main()