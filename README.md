# Airbnb London MLOps

## Project Overview

An end-to-end MLOps project based on the Inside Airbnb London dataset.

The project aims to build a reproducible machine learning workflow covering data ingestion, preprocessing, model training, experiment tracking, containerized deployment, automated testing, continuous integration, and prediction analysis.

## Dataset

The project uses Inside Airbnb data for London, collected across three snapshots in 2026.

- **Source:** Inside Airbnb
- **Task:** Regression
- **Target:** `price`
- **Original dataset:** 20,151 observations
- **Dataset after duplicate removal:** 19,191 observations
- **Input features:** 10

The dataset is loaded directly from S3 using `boto3`.

### Data Split

A chronological split is used instead of random sampling.

| Dataset | Snapshot date | Observations |
|---|---|---:|
| Train | 2026-03-21 | 5,724 |
| Validation | 2026-06-19 | 6,846 |
| Test | 2026-09-17 | 6,621 |

The model and preprocessing transformations are fitted exclusively on the training set. The validation set is used for model selection, while the test set is reserved for final evaluation.

## Model and Evaluation

The final model is a CatBoostRegressor with logarithmic target transformation, integrated into a scikit-learn Pipeline.

The Pipeline includes:

- Missing value imputation
- Feature engineering
- One-hot encoding of categorical features
- CatBoost regression with logarithmic target transformation

The model is trained on the full training dataset without target-based outlier filtering.

### Model Performance

| Metric | Validation | Test |
|---|---:|---:|
| MAE | 88.8802 | 82.2460 |
| RMSE | 349.7251 | 378.1700 |
| R² | 0.4068 | 0.3485 |

The reported metrics were reproduced in Jupyter Notebook, local Python training, and Docker-based training.

The trained Pipeline is serialized using `pickle` and saved to `artifacts/model.pkl` for subsequent inference through the FastAPI service.

## Project Structure

```text
airbnb-london-mlops/
├── .github/             
│   └── workflows/
│   	└── tests.yml       
├── artifacts/              # Generated during training
│   └── model.pkl           # Serialized Pipeline
├── notebooks/
│   ├── 01_training.ipynb
│   ├── 02_pipeline.ipynb
│   └── 03_mlflow.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── pipeline.py
│   ├── train.py
│   ├── generate_predictions.py
│   ├── app.py
│   └── api.py
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_pipeline.py
│   ├── test_serialization.py
│   └── test_api.py
├── .dockerignore
├── .env.example
├── .gitignore
├── compose.yaml
├── Dockerfile
├── Dockerfile.api
├── LICENSE
├── README.md
└── requirements.txt
```

## Tech Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.13 |
| Data processing | NumPy, pandas |
| Machine learning | scikit-learn, CatBoost |
| Object storage | S3, boto3 |
| Experiment tracking | MLflow |
| Containerization | Docker, Docker Compose |
| Model serving | FastAPI, Uvicorn |
| Testing | pytest |
| Continuous integration | GitHub Actions |
| Visualization | Matplotlib, Streamlit, Plotly |
| Development environment | Jupyter Notebook |

## Installation

Clone the repository:

```bash
git clone https://github.com/FrumsM/airbnb-london-mlops.git
cd airbnb-london-mlops
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## S3 Configuration

Create a local `.env` file using `.env.example` as a template and provide the required configuration:

| Variable | Description |
|---|---|
| `AWS_ACCESS_KEY_ID` | S3 access key ID |
| `AWS_SECRET_ACCESS_KEY` | S3 secret access key |
| `AWS_DEFAULT_REGION` | S3 region |
| `S3_ENDPOINT_URL` | S3-compatible storage endpoint |
| `S3_BUCKET_NAME` | S3 bucket name |
| `S3_OBJECT_KEY` | Dataset object key containing all three 2026 snapshots |

The `.env` file must not be committed to the repository.

## Usage

### Local Training

Run the training pipeline from the project root:

```bash
python -m src.train
```

The script automatically loads data from S3, preprocesses
features, trains the model, evaluates its performance,
and saves the fitted pipeline to `artifacts/model.pkl`.

### MLflow Experiment Tracking

Launch Jupyter Notebook from the project root:

```bash
jupyter notebook
```

Open `notebooks/03_mlflow.ipynb` and execute all cells.

The notebook:

* Loads data from S3 and performs temporal data splitting.
* Trains two CatBoost configurations with different hyperparameters.
* Logs model parameters, validation and test metrics, and trained pipelines.
* Compares experiment runs using `mlflow.search_runs()`.

Experiment metadata is stored locally in the SQLite database (`mlflow.db`).

No separate MLflow Tracking Server is required.

### Docker Batch Training

Prerequisites:
- Docker
- Docker Compose
- Configured `.env` file with S3 credentials

Build the image and run the training container:

```bash
docker compose up --build --exit-code-from train train
```

Check the container status:

```bash
docker compose ps -a
```

View training logs:

```bash
docker compose logs train
```

The training container performs the entire ML workflow
and exits with code 0 upon successful completion.

The trained pipeline is saved to `artifacts/model.pkl`
on the host machine through a Docker bind mount.

S3 credentials are passed through environment variables
at runtime and are not included in the Docker image.

### Local API

After training the model, start the API from the project root:

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

The API loads the trained pipeline from `artifacts/model.pkl`
at startup without retraining.

### Docker API and Docker Compose

Build the images and start both services:

```bash
docker compose up --build
```

Docker Compose manages two services:

- `train` — loads data from S3, trains and evaluates the model,
  saves the fitted pipeline, and exits with code 0.
- `api` — starts after successful completion of the training
  service and loads the saved pipeline for inference.

Both services share the `artifacts/` directory through a Docker
bind mount. The API accesses the model artifact in read-only mode.

The API is available at http://localhost:8000.

Interactive API documentation (Swagger UI):
http://localhost:8000/docs.

### Automated Testing

Run all tests from the project root:

```bash
pytest -v
```

The test suite covers:

- Data loading and preparation.
- Preprocessing and feature engineering.
- Pipeline predictions.
- Model serialization and deserialization.
- FastAPI prediction endpoint.

Tests use synthetic data and mock objects. No S3 access,
full model training, or running Docker containers are required.

### Continuous Integration

GitHub Actions automatically runs the test suite on every push
and pull request.

The CI workflow:
- Sets up Ubuntu 24.04 and Python 3.13.9.
- Installs project dependencies.
- Runs all tests using pytest.

No Docker containers, S3 credentials, MLflow server,
or full model training are required.

### Prediction Monitoring with Streamlit

Generate predictions using the trained pipeline:

```bash
python -m src.generate_predictions
```

Launch the Streamlit application:

```bash
streamlit run app.py
```

Open http://localhost:8501 and upload:
- `artifacts/baseline_predictions.csv`
- `artifacts/current_predictions.csv`

The dashboard provides:
- Number of listings.
- Mean and median predicted prices.
- Descriptive statistics and relative changes.
- Prediction distribution comparison.
- Interactive histograms and boxplots.

The application compares June 2026 (validation) and
September 2026 (test) predictions generated by the same model.

No running API, Docker containers, or S3 access
are required to use the dashboard with prepared CSV files.

#### Example Prediction Request

Endpoint: `POST /predict`

Request body:

```json
{
  "latitude": 51.5074,
  "longitude": -0.1278,
  "accommodates": 2,
  "bathrooms": 1,
  "bedrooms": 1,
  "beds": 1,
  "minimum_nights": 2,
  "neighbourhood_cleansed": "Westminster",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}
```

Example response (HTTP 200):

```json
{
  "prediction": 281.7
}
```

The API returns the predicted nightly rental price in GBP.
The prediction value above is illustrative.

All preprocessing and feature engineering steps are performed
automatically by the saved pipeline.

#### Stop the Services

```bash
docker compose down
```

The trained pipeline remains in the local `artifacts/` directory
after the containers are removed.

## License

The source code is licensed under the MIT License. See [LICENSE](LICENSE) for details.

The dataset is provided by Inside Airbnb and is subject to its original licensing terms.
