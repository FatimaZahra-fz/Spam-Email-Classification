"""Train the spam classifier and write model and evaluation artifacts."""

from spam_classifier import train_and_save


if __name__ == "__main__":
    results = train_and_save()
    print(
        "Training complete: "
        f"{results['dataset_count']} emails, "
        f"{results['accuracy']:.1%} holdout accuracy."
    )
