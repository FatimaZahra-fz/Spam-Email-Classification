"""Flask web application for an Email Spam Classifier."""

import json
import os
import sqlite3
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, url_for

from spam_classifier import METRICS_PATH, SpamClassifier, read_dataset, train_and_save

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "models" / "history.sqlite3"

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "change-this-local-development-key")


def database():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute(
        """CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            message TEXT NOT NULL,
            label TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    return connection


def save_prediction(message, result):
    with database() as connection:
        connection.execute(
            "INSERT INTO predictions (message, label, confidence) VALUES (?, ?, ?)",
            (message, result["label"], result["confidence"]),
        )


def get_metrics():
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.context_processor
def shared_template_data():
    data = read_dataset()
    return {
        "dataset_total": len(data),
        "spam_total": int((data["label"] == "spam").sum()),
        "ham_total": int((data["label"] == "ham").sum()),
    }


@app.route("/")
def index():
    metrics = get_metrics()
    with database() as connection:
        recent = connection.execute(
            "SELECT id, label FROM predictions ORDER BY id DESC LIMIT 100"
        ).fetchall()
    return render_template(
        "index.html",
        metrics=metrics,
        spam_predictions=sum(row["label"] == "spam" for row in recent),
        ham_predictions=sum(row["label"] == "ham" for row in recent),
    )


@app.route("/detect", methods=["GET", "POST"])
def detect():
    result = None
    message = ""
    if request.method == "POST":
        message = request.form.get("message", "").strip()
        try:
            result = SpamClassifier().predict(message)
            save_prediction(message, result)
        except ValueError as error:
            flash(str(error), "error")
        except (OSError, json.JSONDecodeError) as error:
            flash(f"Could not load the model: {error}", "error")
    return render_template("detect.html", result=result, message=message)


@app.route("/bulk", methods=["GET", "POST"])
def bulk_analysis():
    results = []
    if request.method == "POST":
        messages = [
            line.strip()
            for line in request.form.get("messages", "").splitlines()
            if line.strip()
        ]
        if not messages:
            flash("Paste one or more email messages, one per line.", "error")
        else:
            try:
                classifier = SpamClassifier()
                for message in messages[:100]:
                    result = classifier.predict(message)
                    save_prediction(message, result)
                    results.append({"message": message, **result})
                if len(messages) > 100:
                    flash("Only the first 100 messages were analyzed.", "info")
            except (OSError, json.JSONDecodeError, ValueError) as error:
                flash(f"Bulk analysis could not be completed: {error}", "error")
    return render_template("bulk_analysis.html", results=results)


@app.route("/dataset")
def dataset():
    data = read_dataset()
    return render_template("dataset.html", rows=data.to_dict(orient="records"))


@app.route("/training", methods=["GET", "POST"])
def model_training():
    if request.method == "POST":
        try:
            metrics = train_and_save()
            flash(
                f"Model trained on {metrics['dataset_count']} emails. "
                f"Holdout accuracy: {metrics['accuracy']:.1%}.",
                "success",
            )
        except (OSError, ValueError) as error:
            flash(f"Training failed: {error}", "error")
        return redirect(url_for("model_training"))
    return render_template("model_training.html", metrics=get_metrics())


@app.route("/performance")
def performance():
    return render_template("performance.html", metrics=get_metrics())


@app.route("/history")
def history():
    with database() as connection:
        rows = connection.execute(
            "SELECT id, message, label, confidence, created_at "
            "FROM predictions ORDER BY id DESC LIMIT 200"
        ).fetchall()
    return render_template("history.html", rows=rows)


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
