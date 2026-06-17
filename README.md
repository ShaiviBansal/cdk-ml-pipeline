# Automated ML Pipeline with Infrastructure as Code (AWS CDK)

An XGBoost income-prediction model trained on the UCI Adult Income dataset, containerized for AWS Lambda, and served through API Gateway — with the entire infrastructure (S3, ECR, Lambda, API Gateway, IAM) defined as code using AWS CDK (Python) and deployable with a single `cdk deploy`.

## Architecture

- **Model**: XGBoost classifier trained on UCI Adult Income (32,561 records, predicting income above/below $50K)
- **Container**: Lambda-compatible Docker image (AWS's official `public.ecr.aws/lambda/python:3.10` base image) packaging the model, encoders, and a Lambda handler
- **Infrastructure as code**: AWS CDK (Python) defines an S3 bucket (model artifact storage), a Lambda function built directly from the Dockerfile, and an API Gateway REST API routing all requests to the function — all provisioned with `cdk deploy`
- **CI**: GitHub Actions runs `cdk synth` on every push, validating the infrastructure code compiles into valid CloudFormation (this is validation only, not automated deployment — see note below)

## Setup

### Prerequisites

- An AWS account (free tier is sufficient) with the AWS CLI installed and configured (`aws configure`)
- Node.js and the AWS CDK CLI (`npm install -g aws-cdk`)
- Docker Desktop running locally
- Python 3.10

### Steps

1. Download the dataset:
   ```
   curl -o adult.data https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
   ```

2. Create a virtual environment and install dependencies:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   pip install pandas scikit-learn "xgboost==2.1.4"
   ```

3. Train the model (also writes `model_artifacts/` for the S3 deployment):
   ```
   python train_model.py
   ```

4. Bootstrap your AWS account for CDK (one-time per account/region):
   ```
   cdk bootstrap
   ```

5. Validate the infrastructure code locally before deploying:
   ```
   cdk synth
   ```

6. Deploy:
   ```
   cdk deploy
   ```

7. Test the live endpoint (the deploy output prints the real API URL):
   ```
   curl.exe -X POST "<your-api-endpoint>" -d "@test_payload.json"
   ```

## A real platform bug worth knowing about

The initial deployment returned `"Endpoint request timed out"` despite the Lambda function being configured with a 30-second timeout. The actual cause: AWS Lambda enforces a separate, hard 10-second limit on the "Init phase" (everything that runs before the handler is called — in this case, importing `xgboost`/`scikit-learn`/`pandas`/`numpy` and unpickling the model), independent of the configured function timeout. At the original 512MB memory allocation, this initialization took just over 10 seconds on a cold start, causing Lambda to kill and automatically retry it — and the combined delay from the failed init plus the retry exceeded API Gateway's own fixed ~29-second integration timeout. The fix was increasing Lambda's memory to 1536MB (Lambda allocates CPU proportionally to memory, so more memory speeds up both the init and invoke phases); after the fix, cold starts succeeded and warm invocations responded in under 200ms.

A second real issue: the most recent XGBoost release (3.x) failed to install inside the Lambda container with a `cmake`-related build error, because no prebuilt wheel was available for the older glibc version on the AWS Lambda base image (Amazon Linux 2). The fix was pinning `xgboost==2.1.4`, which ships a `manylinux2014`-compatible wheel, and retraining the model locally with that same version to keep training and serving consistent.

## Note on CI/CD scope

The GitHub Actions workflow runs `cdk synth` on every push, validating that the CDK code synthesizes into a valid CloudFormation template (including building the Docker image, since CDK computes an asset hash from it during synth). It does not automatically deploy to AWS — that was a deliberate scope decision to avoid storing AWS credentials in GitHub Secrets for this project. Deployment (`cdk deploy`) is run manually from a local machine with configured AWS credentials.

## Cleanup

To avoid leaving live AWS resources running, tear down the stack when done:
```
cdk destroy
```
