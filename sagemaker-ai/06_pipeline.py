# 06_pipeline.py
# SageMaker AI – Step 6: ML Pipelines
# Build an end-to-end ML workflow with SageMaker Pipelines.

import sagemaker
from sagemaker import get_execution_role
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import TrainingStep, CreateModelStep, TransformStep
from sagemaker.workflow.parameters import ParameterString, ParameterFloat
from sagemaker.inputs import TrainingInput
from sagemaker.estimator import Estimator
from sagemaker.model import Model
from sagemaker.transformer import Transformer


def get_session_and_role():
    """Setup SageMaker session."""
    session = sagemaker.Session()
    try:
        role = get_execution_role()
    except ValueError:
        role = "arn:aws:iam::YOUR_ACCOUNT_ID:role/SageMakerExecutionRole"
    return session, role


def create_pipeline(session, role):
    """
    Create a SageMaker Pipeline that:
    1. Trains an XGBoost model
    2. Creates a SageMaker Model
    3. Runs batch transform for evaluation
    """
    bucket = session.default_bucket()
    region = session.boto_region_name

    # =============================================
    # Pipeline Parameters (configurable at runtime)
    # =============================================
    train_data_uri = ParameterString(
        name="TrainDataUri",
        default_value=f"s3://{bucket}/sagemaker-tutorial/abalone/train"
    )

    validation_data_uri = ParameterString(
        name="ValidationDataUri",
        default_value=f"s3://{bucket}/sagemaker-tutorial/abalone/validation"
    )

    instance_type = ParameterString(
        name="TrainingInstanceType",
        default_value="ml.m5.xlarge"
    )

    learning_rate = ParameterFloat(
        name="LearningRate",
        default_value=0.2
    )

    # =============================================
    # Step 1: Training Step
    # =============================================
    xgboost_image = sagemaker.image_uris.retrieve("xgboost", region, "1.7-1")

    estimator = Estimator(
        image_uri=xgboost_image,
        role=role,
        instance_count=1,
        instance_type=instance_type,
        output_path=f"s3://{bucket}/sagemaker-tutorial/abalone/pipeline-output",
        sagemaker_session=session,
        base_job_name="pipeline-abalone"
    )

    estimator.set_hyperparameters(
        objective="reg:squarederror",
        num_round=100,
        max_depth=5,
        eta=learning_rate,
        subsample=0.8,
        eval_metric="rmse"
    )

    training_step = TrainingStep(
        name="TrainModel",
        estimator=estimator,
        inputs={
            "train": TrainingInput(s3_data=train_data_uri, content_type="text/csv"),
            "validation": TrainingInput(s3_data=validation_data_uri, content_type="text/csv")
        }
    )

    # =============================================
    # Step 2: Create Model Step
    # =============================================
    model = Model(
        image_uri=xgboost_image,
        model_data=training_step.properties.ModelArtifacts.S3ModelArtifacts,
        role=role,
        sagemaker_session=session
    )

    create_model_step = CreateModelStep(
        name="CreateModel",
        model=model,
        inputs=sagemaker.inputs.CreateModelInput(instance_type="ml.m5.large")
    )

    # =============================================
    # Step 3: Batch Transform Step
    # =============================================
    transformer = Transformer(
        model_name=create_model_step.properties.ModelName,
        instance_count=1,
        instance_type="ml.m5.large",
        output_path=f"s3://{bucket}/sagemaker-tutorial/abalone/pipeline-eval",
        sagemaker_session=session
    )

    transform_step = TransformStep(
        name="BatchEvaluate",
        transformer=transformer,
        inputs=sagemaker.inputs.TransformInput(
            data=validation_data_uri,
            content_type="text/csv",
            split_type="Line"
        )
    )

    # =============================================
    # Build the Pipeline
    # =============================================
    pipeline = Pipeline(
        name="AbalonePredictionPipeline",
        parameters=[
            train_data_uri,
            validation_data_uri,
            instance_type,
            learning_rate
        ],
        steps=[training_step, create_model_step, transform_step],
        sagemaker_session=session
    )

    return pipeline


def show_pipeline_concepts():
    """Explain SageMaker Pipeline concepts."""
    print("""
  SageMaker Pipelines – Key Concepts:
  
  ┌─────────────────────────────────────────────────────┐
  │                    Pipeline                          │
  │                                                      │
  │  Parameters:  Configurable inputs (data URIs, etc.)  │
  │                                                      │
  │  ┌──────────┐    ┌──────────┐    ┌──────────────┐   │
  │  │  Step 1   │ →  │  Step 2   │ →  │   Step 3      │  │
  │  │  Train    │    │  Create   │    │   Batch       │  │
  │  │  Model    │    │  Model    │    │   Transform   │  │
  │  └──────────┘    └──────────┘    └──────────────┘   │
  │                                                      │
  │  Additional step types:                              │
  │  - ProcessingStep  (data prep)                       │
  │  - ConditionStep   (if/else branching)               │
  │  - RegisterModel   (model registry)                  │
  │  - QualityCheck    (model quality gates)              │
  │  - ClarifyCheck    (bias detection)                  │
  │  - LambdaStep      (custom logic)                   │
  │  - CallbackStep    (human approval)                  │
  └─────────────────────────────────────────────────────┘
  
  MLOps Features:
  - Model Registry: Version and approve models
  - Experiments: Track runs and compare metrics
  - Model Cards: Document model details
  - Model Monitor: Detect drift in production
  - Lineage Tracking: Full data/model provenance
    """)


def main():
    print("=" * 60)
    print("SageMaker AI – ML Pipelines")
    print("=" * 60)

    session, role = get_session_and_role()

    # Show concepts
    show_pipeline_concepts()

    if "YOUR_ACCOUNT_ID" in role:
        print("Update the role ARN or run from SageMaker notebook.")
        print("\nPipeline pattern:")
        print("""
  # 1. Define steps
  training_step = TrainingStep(...)
  model_step = CreateModelStep(...)
  
  # 2. Build pipeline
  pipeline = Pipeline(
      name="MyPipeline",
      steps=[training_step, model_step],
  )
  
  # 3. Create/update in SageMaker
  pipeline.upsert(role_arn=role)
  
  # 4. Start an execution
  execution = pipeline.start()
  execution.wait()
  
  # 5. List executions
  executions = pipeline.list_executions()
        """)
        return

    # Create the pipeline
    pipeline = create_pipeline(session, role)

    print("--- Creating Pipeline ---")

    # Upsert (create or update) the pipeline
    pipeline.upsert(role_arn=role)
    print(f"Pipeline created: {pipeline.name}")

    # Start an execution
    print("\n--- Starting Pipeline Execution ---")
    execution = pipeline.start()
    print(f"Execution ARN: {execution.arn}")
    print("Waiting for execution to complete...")
    execution.wait()

    # Check status
    print(f"\nExecution status: {execution.describe()['PipelineExecutionStatus']}")
    print(f"\nNext: Run 07_cleanup.py to clean up all resources")


if __name__ == "__main__":
    main()
