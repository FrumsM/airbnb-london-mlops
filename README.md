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

```
airbnb-london-mlops/
├── notebooks/           # ML experiments and research
├── src/                 # Reusable Python modules
├── .env.example         # Environment configuration template
├── .gitignore           # Git exclusion rules
├── LICENSE              # Project license
├── README.md            # Project documentation
└── requirements.txt     # Python dependencies
```

## Tech Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Data processing | NumPy, pandas |
| Machine learning | scikit-learn |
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

## License

The source code is licensed under the MIT License. See [LICENSE](LICENSE) for details.

The dataset is provided by Inside Airbnb and is subject to its original licensing terms.
