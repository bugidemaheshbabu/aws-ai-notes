# 03_deploy_endpoint.py
# SageMaker AI – Step 3: Deploy Model to Endpoint
# Deploy the trained model to a real-time inference endpoint.

import json
import boto3
import sagemaker
import numpy as np
from sagemaker import get_execution_role
from sagemaker.predictor import Predictor
from sagemaker.serializers import CSVSerializer
from sagemaker.deserializers import JSONDeserializer


def get_session_and_role():
    """Setup SageMaker session."""
    session = sagemaker.Session()
    try:
        role = get_execution_role()
    except ValueError:
        role = "arn:aws:iam::YOUR_ACCOUNT_ID:role/SageMakerExecutionRole"
    return session, role


def find_latest_training_job(session):
    """Find the most recent training job."""
    sm_client = session.boto_session.client("sagemaker")

    response = sm_client.list_training_jobs(
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=10,
        NameContains="abalone-xgboost"
    )

    if not response["TrainingJobSummaries"]:
        raise ValueError("No training jobs found. Run 02_train_builtin_algo.py first.")

    job = response["TrainingJobSummaries"][0]
    job_name = job["TrainingJobName"]
    print(f"Found training job: {job_name}")
    print(f"Status: {job['TrainingJobStatus']}")

    # Get the model artifact location
    details = sm_client.describe_training_job(TrainingJobName=job_name)
    model_data = details["ModelArtifacts"]["S3ModelArtifacts"]
    print(f"Model artifact: {model_data}")

    return job_name, model_data


# =====================================================
# Option 1: Real-time Endpoint (always running)
# =====================================================

def deploy_realtime_endpoint(session, role, model_data):
    """
    Deploy to a real-time endpoint.
    The endpoint is always running and ready for low-latency predictions.
    """
    print("\n--- Deploying Real-time Endpoint ---")

    region = session.boto_region_name
    xgboost_image = sagemaker.image_uris.retrieve("xgboost", region, "1.7-1")

    # Create a SageMaker Model
    from sagemaker.model import Model

    model = Model(
        image_uri=xgboost_image,
        model_data=model_data,
        role=role,
        sagemaker_session=session,
        name="abalone-xgboost-model"
    )

    # Deploy to a real-time endpoint
    predictor = model.deploy(
        initial_instance_count=1,
        instance_type="ml.m5.large",
        endpoint_name="abalone-xgboost-endpoint",
        serializer=CSVSerializer(),
        deserializer=JSONDeserializer()
    )

    print(f"Endpoint deployed: {predictor.endpoint_name}")
    return predictor


# =====================================================
# Option 2: Serverless Endpoint (scale to zero)
# =====================================================

def deploy_serverless_endpoint(session, role, model_data):
    """
    Deploy to a serverless endpoint.
    Scales to zero when not in use — you only pay for invocations.
    """
    print("\n--- Deploying Serverless Endpoint ---")

    region = session.boto_region_name
    xgboost_image = sagemaker.image_uris.retrieve("xgboost", region, "1.7-1")

    from sagemaker.model import Model
    from sagemaker.serverless import ServerlessInferenceConfig

    model = Model(
        image_uri=xgboost_image,
        model_data=model_data,
        role=role,
        sagemaker_session=session,
        name="abalone-xgboost-serverless"
    )

    serverless_config = ServerlessInferenceConfig(
        memory_size_in_mb=2048,
        max_concurrency=5
    )

    predictor = model.deploy(
        serverless_inference_config=serverless_config,
        endpoint_name="abalone-xgboost-serverless",
        serializer=CSVSerializer(),
        deserializer=JSONDeserializer()
    )

    print(f"Serverless endpoint deployed: {predictor.endpoint_name}")
    return predictor


# =====================================================
# Invoke the Endpoint
# =====================================================

def invoke_endpoint(predictor):
    """Send test data to the endpoint and get predictions."""
    print("\n--- Invoking Endpoint ---")

    # Test data: Sex, Length, Diameter, Height, WholeWeight, ShuckedWeight, VisceraWeight, ShellWeight
    # (no target column — that's what we're predicting)
    test_samples = [
        [0, 0.455, 0.365, 0.095, 0.514, 0.2245, 0.101, 0.15],    # Male
        [1, 0.530, 0.420, 0.135, 0.677, 0.2565, 0.1415, 0.21],   # Female
        [2, 0.350, 0.265, 0.090, 0.226, 0.0995, 0.0485, 0.07],   # Infant
    ]

    labels = ["Male adult", "Female adult", "Infant"]

    for sample, label in zip(test_samples, labels):
        csv_data = ",".join(str(v) for v in sample)
        prediction = predictor.predict(csv_data)
        predicted_rings = float(prediction) if isinstance(prediction, (int, float, str)) else prediction
        print(f"  {label:15s} → Predicted rings: {predicted_rings} (age ≈ {float(str(predicted_rings).strip()) + 1.5:.1f} years)")


def invoke_with_boto3(endpoint_name):
    """
    Invoke endpoint using boto3 directly (useful from any application).
    """
    print("\n--- Invoking with boto3 ---")

    runtime = boto3.client("sagemaker-runtime")

    test_data = "0,0.455,0.365,0.095,0.514,0.2245,0.101,0.15"

    response = runtime.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="text/csv",
        Body=test_data.encode("utf-8")
    )

    result = response["Body"].read().decode("utf-8")
    print(f"  Raw response: {result}")
    print(f"  Predicted rings: {float(result.strip()):.2f}")


def main():
    print("=" * 60)
    print("SageMaker AI – Deploy Model to Endpoint")
    print("=" * 60)

    session, role = get_session_and_role()

    if "YOUR_ACCOUNT_ID" in role:
        print("\nPlease update the role ARN or run from SageMaker notebook.")
        print("\nShowing deployment code patterns instead:\n")
        print("  # Real-time endpoint (always on):")
        print("  predictor = model.deploy(instance_type='ml.m5.large', initial_instance_count=1)")
        print("  result = predictor.predict(data)")
        print()
        print("  # Serverless endpoint (scale to zero):")
        print("  predictor = model.deploy(serverless_inference_config=ServerlessInferenceConfig(...))")
        print("  result = predictor.predict(data)")
        print()
        print("  # Cleanup:")
        print("  predictor.delete_endpoint()")
        return

    # Find the latest trained model
    job_name, model_data = find_latest_training_job(session)

    # Deploy (choose one)
    predictor = deploy_realtime_endpoint(session, role, model_data)
    # predictor = deploy_serverless_endpoint(session, role, model_data)

    # Invoke
    invoke_endpoint(predictor)
    invoke_with_boto3(predictor.endpoint_name)

    print(f"\nEndpoint '{predictor.endpoint_name}' is running.")
    print("IMPORTANT: Delete the endpoint when done to avoid charges!")
    print("  predictor.delete_endpoint()")
    print(f"\nNext: Run 04_batch_transform.py for batch inference")


if __name__ == "__main__":
    main()
