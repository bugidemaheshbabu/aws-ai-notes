# 04_batch_transform.py
# SageMaker AI – Step 4: Batch Transform
# Run inference on large datasets without deploying an endpoint.

import os
import boto3
import sagemaker
import numpy as np
import pandas as pd
from sagemaker import get_execution_role
from sagemaker.transformer import Transformer


def get_session_and_role():
    """Setup SageMaker session."""
    session = sagemaker.Session()
    try:
        role = get_execution_role()
    except ValueError:
        role = "arn:aws:iam::YOUR_ACCOUNT_ID:role/SageMakerExecutionRole"
    return session, role


def find_model_data(session):
    """Find the model artifact from the latest training job."""
    sm_client = session.boto_session.client("sagemaker")
    response = sm_client.list_training_jobs(
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=5,
        NameContains="abalone-xgboost"
    )

    if not response["TrainingJobSummaries"]:
        raise ValueError("No training jobs found. Run 02_train_builtin_algo.py first.")

    job_name = response["TrainingJobSummaries"][0]["TrainingJobName"]
    details = sm_client.describe_training_job(TrainingJobName=job_name)
    return details["ModelArtifacts"]["S3ModelArtifacts"]


def prepare_batch_data(session):
    """
    Prepare a batch dataset for transform.
    In real use, this would be your large dataset to score.
    """
    bucket = session.default_bucket()
    prefix = "sagemaker-tutorial/abalone/batch"

    # Generate test data (no target column)
    np.random.seed(42)
    n = 100
    test_data = pd.DataFrame({
        "Sex": np.random.choice([0, 1, 2], n),
        "Length": np.random.uniform(0.1, 0.8, n).round(3),
        "Diameter": np.random.uniform(0.05, 0.65, n).round(3),
        "Height": np.random.uniform(0.0, 0.25, n).round(3),
        "WholeWeight": np.random.uniform(0.01, 2.5, n).round(3),
        "ShuckedWeight": np.random.uniform(0.005, 1.5, n).round(3),
        "VisceraWeight": np.random.uniform(0.001, 0.8, n).round(3),
        "ShellWeight": np.random.uniform(0.001, 0.7, n).round(3),
    })

    os.makedirs("data", exist_ok=True)
    test_data.to_csv("data/batch_input.csv", index=False, header=False)

    # Upload to S3
    input_s3 = session.upload_data(
        "data/batch_input.csv",
        bucket=bucket,
        key_prefix=f"{prefix}/input"
    )

    output_s3 = f"s3://{bucket}/{prefix}/output"

    print(f"Batch input:  {input_s3}")
    print(f"Batch output: {output_s3}")
    print(f"Records: {n}")

    return input_s3, output_s3


def run_batch_transform(session, role, model_data, input_s3, output_s3):
    """
    Run a batch transform job.
    This processes the entire input dataset and saves predictions to S3.
    """
    region = session.boto_region_name
    xgboost_image = sagemaker.image_uris.retrieve("xgboost", region, "1.7-1")

    # Create a SageMaker Model (if not already created)
    from sagemaker.model import Model

    model = Model(
        image_uri=xgboost_image,
        model_data=model_data,
        role=role,
        sagemaker_session=session
    )

    # Create the Transformer
    transformer = model.transformer(
        instance_count=1,
        instance_type="ml.m5.large",
        output_path=output_s3,
        strategy="MultiRecord",      # Process multiple records per request
        max_payload=6,                # Max payload size in MB
        assemble_with="Line"          # Output format
    )

    # Start the transform job
    print("\nStarting batch transform job...")
    print("This will take a few minutes...\n")

    transformer.transform(
        data=input_s3,
        content_type="text/csv",
        split_type="Line",           # Split input by newline
        wait=True,
        logs=True
    )

    print(f"\nBatch transform complete!")
    print(f"Results: {output_s3}")

    return transformer


def download_results(session, output_s3):
    """Download and display batch transform results."""
    print("\n--- Batch Transform Results ---")

    # Parse S3 path
    parts = output_s3.replace("s3://", "").split("/", 1)
    bucket = parts[0]
    prefix = parts[1] if len(parts) > 1 else ""

    s3 = boto3.client("s3")

    # List output files
    response = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)

    for obj in response.get("Contents", []):
        key = obj["Key"]
        if key.endswith(".out"):
            # Download and display
            result = s3.get_object(Bucket=bucket, Key=key)
            body = result["Body"].read().decode("utf-8")
            predictions = body.strip().split("\n")

            print(f"\nFile: {key}")
            print(f"Total predictions: {len(predictions)}")
            print(f"First 10 predictions:")
            for i, pred in enumerate(predictions[:10]):
                print(f"  [{i+1}] Predicted rings: {float(pred.strip()):.2f}")


def main():
    print("=" * 60)
    print("SageMaker AI – Batch Transform")
    print("=" * 60)

    session, role = get_session_and_role()

    if "YOUR_ACCOUNT_ID" in role:
        print("\nPlease update the role ARN or run from SageMaker notebook.")
        print("\nBatch Transform pattern:")
        print("""
  # 1. Create a transformer from a model
  transformer = model.transformer(
      instance_count=1,
      instance_type="ml.m5.large",
      output_path="s3://bucket/output"
  )
  
  # 2. Run the transform job
  transformer.transform(
      data="s3://bucket/input/data.csv",
      content_type="text/csv",
      split_type="Line"
  )
  
  # 3. Results are saved to the output path in S3
  # Each input file gets a corresponding .out file
        """)
        return

    # Find model
    model_data = find_model_data(session)
    print(f"Model: {model_data}")

    # Prepare batch data
    input_s3, output_s3 = prepare_batch_data(session)

    # Run batch transform
    transformer = run_batch_transform(session, role, model_data, input_s3, output_s3)

    # Download results
    download_results(session, output_s3)

    print(f"\nNext: Run 05_jumpstart_model.py to deploy foundation models")


if __name__ == "__main__":
    main()
