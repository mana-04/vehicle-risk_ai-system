
# Vehicle Risk AI System

Unsupervised buyer-risk segmentation for used vehicle listings, built on engineered domain features, a deep autoencoder for representation learning, and a Gaussian Mixture Model for soft probabilistic clustering. Deployed as an interactive Streamlit app with an integrated LLM chatbot for buyer guidance.


## How It Works

1. **Data** — a 200,000-row sample drawn from a used-vehicle pricing dataset.
2. **Feature engineering** — `vehicle_age`, `mileage_per_year`, `price_deviation_ratio` (deviation from the make/model average price), `mileage_stress` (actual vs. expected mileage for the vehicle's age), `vehicle_wear_index`, and a mapped `condition_score`.
3. **Preprocessing** — a `ColumnTransformer` applying `StandardScaler` to numeric features and `OneHotEncoder` to categorical features (`fuel_type`, `transmission`, `body_type`, `seller_type`).
4. **Dimensionality reduction** — a symmetric autoencoder (128 → 64 → 32 → 16 → 32 → 64 → 128) trained to reconstruct the preprocessed feature vector, with early stopping on validation loss. Only the encoder half is kept for inference.
5. **Clustering** — a Gaussian Mixture Model fit on the 16-dimensional encoded representation. Three covariance types (`full`, `tied`, `diag`) are compared by silhouette score and the best-performing one is kept. The 3 resulting components are mapped to Low / Medium / High buyer-risk tiers, each carrying a confidence score from `predict_proba`.

### Why a Gaussian Mixture Model instead of a hard clustering method (e.g. KMeans)

Real buyer-risk profiles overlap rather than separating into clean boundaries — a borderline vehicle (moderate mileage, decent condition, one prior owner) doesn't belong to a single discrete cluster the way KMeans would force it to. A GMM's soft, probabilistic assignment captures that ambiguity directly: every prediction comes with a `predict_proba` confidence score instead of a false sense of certainty. That's the deliberate trade-off behind accepting a modest silhouette score in exchange for probabilistically honest outputs.

## App Features

- **Prediction System** — interactive form for vehicle attributes; runs the real trained pipeline end-to-end and returns the assigned risk cluster, model confidence, wear index, a recommended buyer action/strategy, and a cluster-probability breakdown chart.
- **Chatbot Assistant** — a Llama 3.1 (8B) chatbot via the Groq API for conversational vehicle-buying questions.
- **File Analysis** — upload any CSV for an instant preview, column-type summary, and descriptive statistics.

## Tech Stack

Python · scikit-learn · TensorFlow / Keras · pandas · NumPy · Streamlit · Groq API (Llama 3.1)

## Repository Structure

```
.
├── app.py                    # Streamlit app (3 tabs)
├── vehicle_preprocessor.pkl  # Fitted ColumnTransformer
├── vehicle_gmm.pkl           # Fitted Gaussian Mixture Model
├── vehicle_encoder.h5        # Trained autoencoder (encoder half only)
├── requirements.txt          # Pinned dependencies
├── runtime.txt                # Pinned Python version
└── README.md
```

This project demonstrates the integration of:
- Machine Learning
- Deep Learning
- Customer Risk Analysis
- Explainable AI
- Decision Support Systems
- Interactive Web Applications
to create an intelligent vehicle analytics platform for modern automobile dealerships.

