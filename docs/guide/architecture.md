# Architecture

![BarahAI architecture](../architecture.png)

The diagram is code (`docs/architecture.py`); the Diagram workflow renders it whenever it
changes.

| Place | What happens there |
|---|---|
| Laptop | The DVC pipeline makes data, trains, evaluates and registers models; MLflow logs every run |
| S3 | DVC stores every version of the data and models; a second bucket keeps nightly database backups |
| GitHub | Code and `dvc.lock`; pull requests; CI on every push; deploys after approval |
| ECR | One server image per commit |
| EC2 | One t3.small server running the Docker Compose stack |

**Why this shape.** The model is small and runs on a CPU, so one server is enough and keeps
the cost low. Everything that defines the system is in the repository: the pipeline
(`dvc.yaml`, `params.yaml`), the image (`Dockerfile`), the service stack (`compose.yaml`), the
cloud resources (`infra/aws.yaml`) and the automation (`.github/workflows`).

## Storage

| Thing | Stored in | Why |
|---|---|---|
| Code and settings | Git | built for text and history |
| Data and models | DVC in S3 | Git is bad at large binary files |
| Images | ECR | the server pulls from it inside AWS |
| Recorded games | SQLite on a Docker volume, backed up to S3 nightly | small and simple |
