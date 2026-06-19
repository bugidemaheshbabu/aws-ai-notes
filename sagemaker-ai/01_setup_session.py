# 01_setup_session.py
# SageMaker AI – Step 1: Setup Session
# Configure the SageMaker session, IAM role, and default S3 bucket.

import boto3
import sagemaker
from sagemaker import get_execution_role


def setup_local():
    """
    Setup for running from a local machine (not a SageMaker notebook).
    Requires: aws configure (or environment variables set).
    """
    print("=" * 60)
    print("SageMaker AI – Session Setup (Local Machine)")
    print("=" * 60)

    # Create a SageMaker session
    boto_session = boto3.Session()
    session = sagemaker.Session(boto_session=boto_session)

    # Get the default region
    region = boto_session.region_name
    print(f"Region: {region}")

    # Default S3 bucket (SageMaker creates one if it doesn't exist)
    bucket = session.default_bucket()
    print(f"Default S3 Bucket: {bucket}")

    # IAM Role: When running locally, specify the role ARN directly
    # Replace with your SageMaker execution role ARN
    role = "arn:aws:iam::YOUR_ACCOUNT_ID:role/SageMakerExecutionRole"

    print(f"Role: {role}")
    print(f"Account ID: {boto_session.client('sts').get_caller_identity()['Account']}")

    return session, role, bucket, region


def setup_notebook():
    """
    Setup for running from a SageMaker Notebook or Studio.
    The execution role is automatically available.
    """
    print("=" * 60)
    print("SageMaker AI – Session Setup (Notebook/Studio)")
    print("=" * 60)

    session = sagemaker.Session()
    role = get_execution_role()  # Auto-detected in SageMaker environments
    bucket = session.default_bucket()
    region = session.boto_region_name

    print(f"Region: {region}")
    print(f"Default S3 Bucket: {bucket}")
    print(f"Role: {role}")

    return session, role, bucket, region


def create_sagemaker_role():
    """
    Create an IAM role for SageMaker (run this once if you don't have a role).
    """
    import json

    iam = boto3.client("iam")
    role_name = "SageMakerExecutionRole"

    trust_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "sagemaker.amazonaws.com"},
                "Action": "sts:AssumeRole"
            }
        ]
    }

    try:
        response = iam.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=json.dumps(trust_policy),
            Description="Execution role for SageMaker AI"
        )

        # Attach the SageMaker full access policy
        iam.attach_role_policy(
            RoleName=role_name,
            PolicyArn="arn:aws:iam::aws:policy/AmazonSageMakerFullAccess"
        )

        # Attach S3 full access for data
        iam.attach_role_policy(
            RoleName=role_name,
            PolicyArn="arn:aws:iam::aws:policy/AmazonS3FullAccess"
        )

        role_arn = response["Role"]["Arn"]
        print(f"Created SageMaker role: {role_arn}")
        return role_arn

    except iam.exceptions.EntityAlreadyExistsException:
        response = iam.get_role(RoleName=role_name)
        role_arn = response["Role"]["Arn"]
        print(f"Role already exists: {role_arn}")
        return role_arn


def show_available_algorithms(session):
    """Show some commonly used built-in algorithms."""
    region = session.boto_region_name

    algorithms = {
        "XGBoost": "xgboost",
        "Linear Learner": "linear-learner",
        "K-Means": "kmeans",
        "Random Cut Forest": "randomcutforest",
        "Image Classification": "image-classification",
        "Object Detection": "object-detection",
        "Seq2Seq": "seq2seq",
    }

    print("\n--- Available Built-in Algorithms ---")
    for name, algo_name in algorithms.items():
        try:
            uri = sagemaker.image_uris.retrieve(algo_name, region)
            print(f"  {name:25s} → {uri[:60]}...")
        except Exception:
            print(f"  {name:25s} → (not available in {region})")


def main():
    # Detect environment
    try:
        session, role, bucket, region = setup_notebook()
    except ValueError:
        session, role, bucket, region = setup_local()

    print(f"\n--- Session Summary ---")
    print(f"  Region:    {region}")
    print(f"  Bucket:    s3://{bucket}")
    print(f"  Role:      {role}")

    # Show available algorithms
    show_available_algorithms(session)

    print(f"\nSetup complete!")
    print(f"Next: Run 02_train_builtin_algo.py to train a model")

    return session, role, bucket, region


if __name__ == "__main__":
    main()
