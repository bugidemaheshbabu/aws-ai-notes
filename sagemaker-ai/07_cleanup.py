# 07_cleanup.py
# SageMaker AI – Step 7: Clean Up Resources
# Delete all SageMaker resources to avoid ongoing charges.

import boto3
import sagemaker
from botocore.exceptions import ClientError


def delete_endpoints(sm_client):
    """Delete all tutorial endpoints."""
    print("\n--- Deleting Endpoints ---")

    endpoint_names = [
        "abalone-xgboost-endpoint",
        "abalone-xgboost-serverless",
    ]

    # Also find any JumpStart endpoints
    response = sm_client.list_endpoints(
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=20
    )

    for ep in response["Endpoints"]:
        if "abalone" in ep["EndpointName"].lower() or "jumpstart" in ep["EndpointName"].lower():
            if ep["EndpointName"] not in endpoint_names:
                endpoint_names.append(ep["EndpointName"])

    for name in endpoint_names:
        try:
            sm_client.delete_endpoint(EndpointName=name)
            print(f"  Deleted endpoint: {name}")
        except ClientError as e:
            if "Could not find" in str(e):
                print(f"  Endpoint not found: {name}")
            else:
                print(f"  Error: {e}")

    # Delete endpoint configs
    for name in endpoint_names:
        try:
            sm_client.delete_endpoint_config(EndpointConfigName=name)
            print(f"  Deleted endpoint config: {name}")
        except ClientError:
            pass


def delete_models(sm_client):
    """Delete all tutorial models."""
    print("\n--- Deleting Models ---")

    model_names = [
        "abalone-xgboost-model",
        "abalone-xgboost-serverless",
    ]

    response = sm_client.list_models(
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=20
    )

    for model in response["Models"]:
        if "abalone" in model["ModelName"].lower():
            if model["ModelName"] not in model_names:
                model_names.append(model["ModelName"])

    for name in model_names:
        try:
            sm_client.delete_model(ModelName=name)
            print(f"  Deleted model: {name}")
        except ClientError as e:
            if "Could not find" in str(e):
                print(f"  Model not found: {name}")
            else:
                print(f"  Error: {e}")


def delete_pipeline(sm_client):
    """Delete the tutorial pipeline."""
    print("\n--- Deleting Pipeline ---")

    try:
        sm_client.delete_pipeline(PipelineName="AbalonePredictionPipeline")
        print("  Deleted pipeline: AbalonePredictionPipeline")
    except ClientError as e:
        if "Could not find" in str(e) or "does not exist" in str(e):
            print("  Pipeline not found")
        else:
            print(f"  Error: {e}")


def delete_s3_artifacts(session):
    """Delete training artifacts from S3."""
    print("\n--- Deleting S3 Artifacts ---")

    bucket = session.default_bucket()
    prefix = "sagemaker-tutorial/abalone/"

    s3 = boto3.resource("s3")
    bucket_resource = s3.Bucket(bucket)

    count = 0
    for obj in bucket_resource.objects.filter(Prefix=prefix):
        obj.delete()
        count += 1

    print(f"  Deleted {count} objects from s3://{bucket}/{prefix}")


def delete_local_data():
    """Delete local data files."""
    print("\n--- Deleting Local Data ---")

    import shutil
    import os

    if os.path.exists("data"):
        shutil.rmtree("data")
        print("  Deleted local data/ directory")
    else:
        print("  No local data/ directory found")


def show_cost_reminders():
    """Show important cost reminders."""
    print("""
  COST REMINDERS:
  
  The following resources incur ongoing charges if not deleted:
  
  1. Endpoints (real-time)     → Charged per hour while running
  2. Endpoints (serverless)    → Charged per invocation (but no idle cost)
  3. Notebook instances        → Charged per hour while running
  4. Training jobs             → One-time cost (auto-stop when complete)
  5. S3 storage                → Charged per GB stored
  6. HyperPod clusters        → Charged per hour per instance
  
  To check for running resources:
    aws sagemaker list-endpoints
    aws sagemaker list-notebook-instances
    aws sagemaker list-training-jobs --status-equals InProgress
    """)


def main():
    print("=" * 60)
    print("SageMaker AI – Cleanup All Resources")
    print("=" * 60)

    session = sagemaker.Session()
    sm_client = session.boto_session.client("sagemaker")

    show_cost_reminders()

    confirm = input("Delete ALL tutorial resources? (yes/no): ").strip().lower()
    if confirm != "yes":
        print("Aborted.")
        return

    # Delete in dependency order
    delete_endpoints(sm_client)
    delete_models(sm_client)
    delete_pipeline(sm_client)
    delete_s3_artifacts(session)
    delete_local_data()

    print("\n" + "=" * 60)
    print("Cleanup complete!")
    print("=" * 60)
    print("\nDouble-check in the AWS Console:")
    print("  SageMaker → Inference → Endpoints (should be empty)")
    print("  SageMaker → Training → Training Jobs (should be Completed/Stopped)")


if __name__ == "__main__":
    main()
