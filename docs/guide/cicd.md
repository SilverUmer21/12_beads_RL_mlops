# CI/CD and AWS

## How changes reach production

1. Every change is a branch and a pull request; `main` is protected (pull requests only,
   no force-pushes) and commits are signed.
2. **CI** runs on every push and pull request.
3. After CI passes on `main`, **Deploy** waits for a person to approve the `production`
   environment, then ships the commit.

## Workflows

| Workflow | When | What it does |
|---|---|---|
| **CI** (`ci.yml`) | every push and pull request | lint (ruff) and tests (pytest, web-page tests, `dvc dag`); build the Python package; engine speed benchmark against `main` (fail if >10% slower); model gate (pull the served models and re-run the puzzle exam); build the image and smoke-test the Compose stack through the proxy |
| **Deploy** (`deploy.yml`) | after CI succeeds on `main`, with approval | OIDC sign-in to AWS; `dvc pull models/serve`; build and push the image to ECR (tagged with the commit); roll it out on EC2 through SSM; check the public health endpoint; roll back if it fails |
| **Ops** (`ops.yml`) | by hand, with approval | `backup`, `restore-drill`, `rollback`, `rollback-drill` |
| **Drift check** (`drift.yml`) | Mondays 03:30 UTC | compare live games with the training games; open an issue on drift |
| **Publish to PyPI** (`publish.yml`) | by hand (TestPyPI) or on a `v*` tag (PyPI) | build, test-install, publish with trusted publishing, GitHub release |
| **Diagram** (`diagram.yml`) | when `docs/architecture.py` changes | render the architecture diagram |
| **Docs** (`docs.yml`) | pushes to `main` that touch the docs | build this site and publish it to GitHub Pages |

Deploys and ops runs share one concurrency group, so they never overlap. CI cancels an older
run on the same branch when a newer push arrives.

## No stored keys: OIDC and SSM

GitHub Actions signs in to AWS with **OIDC**: the workflow receives a short-lived token
signed by GitHub ("a workflow in this repository"), AWS checks it against the role's trust
policy and returns credentials valid for about an hour. There are no AWS keys in GitHub.
Commands reach the server through **SSM Run Command**, so there is no SSH port and no SSH key,
and every command is logged by AWS.

## AWS resources (`infra/aws.yaml`, CloudFormation)

| Resource | Purpose |
|---|---|
| EC2 t3.small (2 vCPU, 2 GB, 20 GB encrypted disk) | runs the Compose stack; CPU is enough for this model |
| Elastic IP + sslip.io hostname | a fixed address with HTTPS and no domain to buy |
| Security group | only ports 80 and 443 open |
| ECR repository | server images |
| S3 backup bucket | nightly database backups: versioned, private, 90-day expiry |
| Data Lifecycle Manager policy | daily disk snapshots, keep 7 |
| IAM roles | instance (pull images, write backups), deploy, read-only CI; least privilege each |
| OIDC provider | trusts GitHub's tokens |

The AMI is a fixed parameter, so a stack update never replaces the server by accident.
Every change to the stack is reviewed as a change set before it runs.

## Rollout and rollback

`deploy/rollout.sh` runs on the server: it logs in to ECR, writes the new image tag to
`.env`, pulls it and restarts the stack, waiting until every container is healthy. If any
step fails, a shell trap restores the image that was running before. If the containers start
but the public site does not answer, the Deploy workflow rolls back too. See
[disaster recovery](../disaster-recovery.md) for the drills.
