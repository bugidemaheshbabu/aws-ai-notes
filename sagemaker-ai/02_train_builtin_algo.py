# 02_train_builtin_algo.py
# SageMaker AI – Step 2: Train with Built-in Algorithm (XGBoost)
# Uses the Abalone dataset to predict age from physical measurements.

import os
import boto3
import sagemaker
import pandas as pd
import numpy as np
from sagemaker import get_execution_role
from sagemaker.estimator import Estimator
from sagemaker.inputs import TrainingInput


def get_session_and_role():
    """Setup SageMaker session."""
    session = sagemaker.Session()
    try:
        role = get_execution_role()
    except ValueError:
        # Local: use a predefined role
        role = "arn:aws:iam::YOUR_ACCOUNT_ID:role/SageMakerExecutionRole"
    return session, role


def prepare_data(session):
    """
    Download and prepare the Abalone dataset.
    This is a classic ML dataset for regression (predicting number of rings → age).
    """
    bucket = session.default_bucket()
    prefix = "sagemaker-tutorial/abalone"

    # Download the dataset
    data_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"

    column_names = [
        "Sex", "Length", "Diameter", "Height", "WholeWeight",
        "ShuckedWeight", "VisceraWeight", "ShellWeight", "Rings"
    ]

    try:
        df = pd.read_csv(data_url, header=None, names=column_names)
    except Exception:
        # Generate synthetic data if download fails
        print("Generating synthetic abalone data...")
        np.random.seed(42)
        n = 1000
        df = pd.DataFrame({
            "Sex": np.random.choice(["M", "F", "I"], n),
            "Length": np.random.uniform(0.1, 0.8, n),
            "Diameter": np.random.uniform(0.05, 0.65, n),
            "Height": np.random.uniform(0.0, 0.25, n),
            "WholeWeight": np.random.uniform(0.01, 2.5, n),
            "ShuckedWeight": np.random.uniform(0.005, 1.5, n),
            "VisceraWeight": np.random.uniform(0.001, 0.8, n),
            "ShellWeight": np.random.uniform(0.001, 0.7, n),
            "Rings": np.random.randint(1, 30, n)
        })

    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Target (Rings) range: {df['Rings'].min()} - {df['Rings'].max()}")

    # Encode categorical variable (Sex: M/F/I → 0/1/2)
    df["Sex"] = df["Sex"].map({"M": 0, "F": 1, "I": 2})

    # XGBoost requires: target column first, no headers
    # Split into train (80%) and validation (20%)
    train = df.sample(frac=0.8, random_state=42)
    validation = df.drop(train.index)

    # Move target to first column (XGBoost requirement for built-in algo)
    cols = ["Rings"] + [c for c in df.columns if c != "Rings"]
    train = train[cols]
    validation = validation[cols]

    # Save locally
    os.makedirs("data", exist_ok=True)
    train.to_csv("data/train.csv", index=False, header=False)
    validation.to_csv("data/validation.csv", index=False, header=False)

    # Upload to S3
    train_s3 = session.upload_data("data/train.csv", bucket=bucket, key_prefix=f"{prefix}/train")
    val_s3 = session.upload_data("data/validation.csv", bucket=bucket, key_prefix=f"{prefix}/validation")

    print(f"\nTrain data: {train_s3}")
    print(f"Validation data: {val_s3}")

    return train_s3, val_s3, bucket, prefix


def train_model(session, role, train_s3, val_s3, bucket, prefix):
    """
    Train an XGBoost model using SageMaker's built-in algorithm.
    """
    region = session.boto_region_name

    # Get the XGBoost container image URI
    xgboost_image = sagemaker.image_uris.retrieve(
        framework="xgboost",
        region=region,
        version="1.7-1"
    )
    print(f"\nXGBoost image: {xgboost_image}")

    # Create the Estimator (defines the training job)
    estimator = Estimator(
        image_uri=xgboost_image,
        role=role,
        instance_count=1,
        instance_type="ml.m5.xlarge",
        output_path=f"s3://{bucket}/{prefix}/output",
        sagemaker_session=session,
        base_job_name="abalone-xgboost"
    )

    # Set hyperparameters
    estimator.set_hyperparameters(
        objective="reg:squarederror",   # Regression task
        num_round=100,                  # Number of boosting rounds
        max_depth=5,                    # Maximum tree depth
        eta=0.2,                        # Learning rate
        subsample=0.8,                  # Subsample ratio
        colsample_bytree=0.8,          # Feature sampling ratio
        eval_metric="rmse"              # Evaluation metric
    )

    # Define training input channels
    train_input = TrainingInput(
        s3_data=train_s3,
        content_type="text/csv"
    )
    val_input = TrainingInput(
        s3_data=val_s3,
        content_type="text/csv"
    )

    # Start the training job
    print("\nStarting training job...")
    print("This will take a few minutes...\n")

    estimator.fit(
        inputs={"train": train_input, "validation": val_input},
        wait=True,
        logs="All"
    )

    print(f"\nTraining complete!")
    print(f"Model artifact: {estimator.model_data}")
    print(f"Training job: {estimator.latest_training_job.name}")

    return estimator


def main():
    print("=" * 60)
    print("SageMaker AI – Train with XGBoost Built-in Algorithm")
    print("=" * 60)

    session, role = get_session_and_role()
    print(f"Role: {role}")

    if "YOUR_ACCOUNT_ID" in role:
        print("\nPlease update the role ARN in get_session_and_role()")
        print("Or run this from a SageMaker notebook/Studio.")
        return

    # Prepare data
    train_s3, val_s3, bucket, prefix = prepare_data(session)

    # Train model
    estimator = train_model(session, role, train_s3, val_s3, bucket, prefix)

    print(f"\nModel artifact saved to: {estimator.model_data}")
    print(f"Next: Run 03_deploy_endpoint.py to deploy the model")


if __name__ == "__main__":
    main()
