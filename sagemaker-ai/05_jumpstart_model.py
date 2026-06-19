# 05_jumpstart_model.py
# SageMaker AI – Step 5: JumpStart Foundation Models
# Deploy pretrained foundation models from the SageMaker JumpStart hub.

import boto3
import sagemaker
from sagemaker import get_execution_role


def get_session_and_role():
    """Setup SageMaker session."""
    session = sagemaker.Session()
    try:
        role = get_execution_role()
    except ValueError:
        role = "arn:aws:iam::YOUR_ACCOUNT_ID:role/SageMakerExecutionRole"
    return session, role


# =====================================================
# EXAMPLE 1: List Available JumpStart Models
# =====================================================

def list_jumpstart_models(session):
    """List popular foundation models available in JumpStart."""
    print("\n--- Popular JumpStart Models ---")

    models = {
        "Text Generation": [
            ("meta-textgeneration-llama-3-2-1b", "Meta Llama 3.2 1B", "ml.g5.2xlarge"),
            ("meta-textgeneration-llama-3-2-3b", "Meta Llama 3.2 3B", "ml.g5.2xlarge"),
            ("huggingface-llm-mistral-7b", "Mistral 7B", "ml.g5.2xlarge"),
            ("huggingface-llm-falcon-7b-bf16", "Falcon 7B", "ml.g5.2xlarge"),
        ],
        "Text Embedding": [
            ("huggingface-sentencesimilarity-all-MiniLM-L6-v2", "MiniLM-L6", "ml.m5.xlarge"),
        ],
        "Image Generation": [
            ("model-txt2img-stabilityai-stable-diffusion-v2-1", "Stable Diffusion v2.1", "ml.g5.xlarge"),
        ],
        "Text Classification": [
            ("huggingface-tc-bert-base-cased", "BERT Base", "ml.m5.xlarge"),
        ],
    }

    for category, model_list in models.items():
        print(f"\n  {category}:")
        for model_id, name, instance in model_list:
            print(f"    {name:30s} ({model_id}) → {instance}")


# =====================================================
# EXAMPLE 2: Deploy a JumpStart Model
# =====================================================

def deploy_jumpstart_model(session, role):
    """
    Deploy a JumpStart model.
    This example deploys a text generation model.
    """
    from sagemaker.jumpstart.model import JumpStartModel

    model_id = "meta-textgeneration-llama-3-2-1b"

    print(f"\n--- Deploying JumpStart Model: {model_id} ---")
    print("This will take several minutes...\n")

    model = JumpStartModel(
        model_id=model_id,
        role=role,
        sagemaker_session=session,
    )

    predictor = model.deploy(
        initial_instance_count=1,
        accept_eula=True  # Required for gated models like Llama
    )

    print(f"Endpoint deployed: {predictor.endpoint_name}")
    return predictor


# =====================================================
# EXAMPLE 3: Invoke a JumpStart LLM
# =====================================================

def invoke_jumpstart_llm(predictor):
    """Send a prompt to the deployed JumpStart LLM."""
    print("\n--- Invoking JumpStart LLM ---")

    payload = {
        "inputs": "What are the main features of Amazon SageMaker?",
        "parameters": {
            "max_new_tokens": 256,
            "temperature": 0.7,
            "top_p": 0.9,
            "do_sample": True
        }
    }

    response = predictor.predict(payload)
    print(f"\nPrompt: {payload['inputs']}")
    print(f"Response: {response}")


# =====================================================
# EXAMPLE 4: Fine-tune a JumpStart Model
# =====================================================

def show_finetune_example():
    """Show how to fine-tune a JumpStart model."""
    print("\n--- Fine-tuning a JumpStart Model ---")

    code = '''
from sagemaker.jumpstart.estimator import JumpStartEstimator

model_id = "meta-textgeneration-llama-3-2-1b"

# Create the estimator for fine-tuning
estimator = JumpStartEstimator(
    model_id=model_id,
    role=role,
    instance_type="ml.g5.2xlarge",
    instance_count=1,
    environment={"accept_eula": "true"},
)

# Set training hyperparameters
estimator.set_hyperparameters(
    instruction_tuned="True",
    epoch="3",
    learning_rate="2e-5",
    max_input_length="1024",
)

# Fine-tune on your data (must be in jsonl format)
# Format: {"text": "### Instruction:\\n...### Response:\\n..."}
estimator.fit(
    inputs={
        "training": "s3://your-bucket/finetune-data/train.jsonl"
    }
)

# Deploy the fine-tuned model
predictor = estimator.deploy(
    initial_instance_count=1,
    instance_type="ml.g5.2xlarge"
)
'''
    print(code)


# =====================================================
# EXAMPLE 5: SageMaker Canvas (No-code ML)
# =====================================================

def show_canvas_info():
    """Show information about SageMaker Canvas (no-code ML)."""
    print("\n--- SageMaker Canvas (No-Code ML) ---")
    print("""
  SageMaker Canvas lets non-technical users build ML models
  without writing code:
  
  1. Import data (CSV, S3, Redshift, Snowflake, etc.)
  2. Select the target column to predict
  3. Canvas automatically:
     - Cleans and prepares data
     - Selects the best algorithm
     - Trains and evaluates models
  4. Generate predictions (batch or real-time)
  5. Share models with data science team
  
  Use cases:
  - Customer churn prediction
  - Sales forecasting
  - Fraud detection
  - Document classification
  
  Access: Amazon SageMaker Console → Canvas
    """)


def main():
    print("=" * 60)
    print("SageMaker AI – JumpStart Foundation Models")
    print("=" * 60)

    session, role = get_session_and_role()

    # List available models
    list_jumpstart_models(session)

    # Show fine-tuning example
    show_finetune_example()

    # Show Canvas info
    show_canvas_info()

    if "YOUR_ACCOUNT_ID" not in role:
        # Deploy (uncomment to actually deploy — costs money!)
        # predictor = deploy_jumpstart_model(session, role)
        # invoke_jumpstart_llm(predictor)
        # predictor.delete_endpoint()
        pass

    print(f"\nIMPORTANT: JumpStart models require GPU instances (ml.g5+).")
    print(f"Delete endpoints when done to avoid charges!")
    print(f"\nNext: Run 06_pipeline.py to build an ML pipeline")


if __name__ == "__main__":
    main()
