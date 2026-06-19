# Amazon SageMaker AI – Learning Plan

## What is Amazon SageMaker AI?

Amazon SageMaker AI (formerly Amazon SageMaker, renamed Dec 2024) is a **fully managed ML service** for the complete machine learning lifecycle: data preparation, training, evaluation, deployment, and monitoring. It provides managed infrastructure, tools, and workflows so you can build, train, and deploy ML models without managing servers.

---

## ML Workflow

```
┌──────────────────────────────────────────────────────────────┐
│                    SageMaker AI ML Lifecycle                   │
│                                                               │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────────────┐ │
│  │ 1. PREPARE   │  │ 2. BUILD     │  │ 3. TRAIN & TUNE      │ │
│  │              │  │              │  │                      │ │
│  │ Data Wrangler│  │ Notebooks    │  │ Built-in Algorithms  │ │
│  │ Feature Store│  │ Studio       │  │ Custom Training      │ │
│  │ Processing   │  │ Autopilot    │  │ HyperPod Clusters    │ │
│  │ Ground Truth │  │ JumpStart    │  │ Hyperparameter Tuning│ │
│  └──────┬──────┘  └──────┬───────┘  └──────────┬───────────┘ │
│         │                │                      │             │
│         ▼                ▼                      ▼             │
│  ┌──────────────────────────────────────────────────────────┐ │
│  │                    4. DEPLOY & SERVE                      │ │
│  │  Real-time Endpoints │ Serverless │ Batch Transform       │ │
│  └──────────────────────────┬───────────────────────────────┘ │
│                             │                                 │
│                             ▼                                 │
│  ┌──────────────────────────────────────────────────────────┐ │
│  │                    5. MONITOR & IMPROVE                   │ │
│  │  Model Monitor │ Clarify (Bias) │ Debugger │ Experiments  │ │
│  └──────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

---

## Key Features

| Category | Features |
|---|---|
| **Environments** | Studio, JupyterLab, Code Editor (VS Code-based), Canvas (no-code), HyperPod |
| **Data Prep** | Data Wrangler, Feature Store, Ground Truth (labeling), Processing Jobs |
| **Training** | Built-in Algorithms, Custom Training Scripts, Autopilot (AutoML), HyperPod |
| **Deployment** | Real-time Endpoints, Serverless Endpoints, Batch Transform, Neo (edge) |
| **MLOps** | Pipelines, Model Registry, Model Cards, Projects (CI/CD), Experiments |
| **Monitoring** | Model Monitor (data drift), Clarify (bias/explainability), Debugger |
| **Foundation Models** | JumpStart (pretrained models), Fine-tuning, Custom Model Import |

---

## Deployment Options

| Type | Use Case | Scaling |
|---|---|---|
| **Real-time Endpoint** | Low-latency inference (< 1s) | Auto-scaling based on traffic |
| **Serverless Endpoint** | Sporadic traffic, cost-sensitive | Scale to zero, pay-per-inference |
| **Batch Transform** | Large offline datasets | Process once, shut down |
| **Async Inference** | Large payloads, long processing | Queue-based with auto-scaling |

---

## Learning Path

| # | File | Topic |
|---|---|---|
| 1 | `01_setup_session.py` | Configure SageMaker session, IAM role, S3 bucket |
| 2 | `02_train_builtin_algo.py` | Train a model using XGBoost built-in algorithm |
| 3 | `03_deploy_endpoint.py` | Deploy model to a real-time endpoint and invoke |
| 4 | `04_batch_transform.py` | Run batch inference on large datasets |
| 5 | `05_jumpstart_model.py` | Deploy pretrained foundation models via JumpStart |
| 6 | `06_pipeline.py` | Build an end-to-end ML pipeline |
| 7 | `07_cleanup.py` | Clean up all resources |

---

## SageMaker vs Bedrock – When to Use What

| Use Case | Service |
|---|---|
| Train custom ML models (classification, regression) | **SageMaker AI** |
| Use pre-built foundation models via API | **Bedrock** |
| Fine-tune foundation models on your data | **Both** (SageMaker for full control, Bedrock for managed) |
| Deploy open-source LLMs on your infrastructure | **SageMaker JumpStart** |
| No-code ML model building | **SageMaker Canvas** |
| Build AI agents | **Bedrock Agents / AgentCore** |
| Production ML pipelines with CI/CD | **SageMaker Pipelines** |

---

## Prerequisites

```bash
pip install -r requirements.txt
```

- AWS account with SageMaker access
- IAM role with `AmazonSageMakerFullAccess`
- AWS credentials configured (`aws configure`)
- S3 bucket for training data and model artifacts

---

## Useful Links

- [SageMaker AI Documentation](https://docs.aws.amazon.com/sagemaker/latest/dg/whatis.html)
- [SageMaker AI Features](https://docs.aws.amazon.com/sagemaker/latest/dg/whatis-features.html)
- [ML Workflow Overview](https://docs.aws.amazon.com/sagemaker/latest/dg/how-it-works-mlconcepts.html)
- [Built-in Algorithms](https://docs.aws.amazon.com/sagemaker/latest/dg/algos.html)
- [SageMaker Python SDK](https://sagemaker.readthedocs.io/)
- [SageMaker Examples (GitHub)](https://github.com/aws/amazon-sagemaker-examples)
- [Bedrock vs SageMaker Decision Guide](https://docs.aws.amazon.com/decision-guides/latest/bedrock-or-sagemaker/bedrock-or-sagemaker.html)
