from itertools import product


def make_search_grid(config):

    training = config["training"]
    heads = config["heads"]

    trials = []

    for head, hidden_dims in heads.items():

        dropout_values = (
            training["dropout"] if hidden_dims else [0.0]
        )

        for lr, dropout in product(
            training["learning_rates"],
            dropout_values
        ):

            trials.append({
                "head": head,
                "hidden_dims": hidden_dims,
                "learning_rate": lr,
                "dropout": dropout,
                "batch_size": training["batch_size"],
                "weight_decay": training["weight_decay"],
                "max_epochs": training["max_epochs"],
                "patience": training["patience"]
            })

    return trials