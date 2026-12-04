<<<<<<< HEAD
# Email Spam Classifier

A Flask web app that classifies email text with a
TF-IDF + Multinomial Naive Bayes model. The interface includes single-email
detection, bulk analysis, a sample dataset browser, model training and
evaluation, and prediction history.

## Run locally

1. Install Python 3.10 or newer.
2. From this folder, create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies and start the app:

   ```powershell
   pip install -r requirements.txt
   python train_model.py
   python app.py
   ```

4. Open <http://127.0.0.1:5000>.

The app also trains and saves the model automatically the first time a
prediction is made if the model files are missing. To retrain after editing
`dataset/spam.csv`, run `python train_model.py` or use the Model Training page.

## Project layout

- `app.py` — Flask routes and prediction history
- `spam_classifier.py` — dataset validation, training and predictions
- `train_model.py` — command-line training entry point
- `dataset/spam.csv` — small, balanced starter dataset for demonstration
- `models/` — generated model, vectorizer, metrics and prediction history
- `templates/` — dashboard and feature pages
- `static/css/style.css`, `static/js/script.js` — responsive UI
- `static/images/logo.jpg` — project logo

The included dataset is intentionally small and is only suitable for a
demonstration. Replace it with a larger, representative, appropriately
licensed dataset before relying on predictions. Holdout metrics can vary with
the dataset and do not guarantee real-world performance.
=======
# Spam-Email-Classification
>>>>>>> 22ae5da8b97c780b8abb866b8b70f218dd7dba66
