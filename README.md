# Airbnb London MLOps

## Project Overview

An end-to-end MLOps project based on the Inside Airbnb London dataset.

The project aims to build a reproducible machine learning workflow covering data ingestion, preprocessing, model training, experiment tracking, containerized deployment, automated testing, continuous integration, and prediction analysis.

## Dataset

The project uses publicly available London Airbnb listings provided by Inside Airbnb.

- **Source:** Inside Airbnb
- **Location:** London, United Kingdom
- **Data type:** Structured tabular data
- **Data storage:** S3-compatible object storage

The source data is accessed directly from S3 using boto3.

## Project Structure

```text
airbnb-london-mlops/
├── artifacts/
│   └── model.pkl
├── notebooks/
│   ├── 01_training.ipynb
│   └── 02_pipeline.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── pipeline.py
│   └── train.py
├── .dockerignore
├── .env.example
├── .gitignore
├── compose.yaml
├── Dockerfile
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
| Model serving | FastAPI |
| Testing | pytest |
| Continuous integration | GitHub Actions |
| Visualization | Matplotlib, Streamlit |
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
| `S3_OBJECT_KEY` | Dataset object key |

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

## License

The source code is licensed under the MIT License. See [LICENSE](LICENSE) for details.

The dataset is provided by Inside Airbnb and is subject to its original licensing terms.
