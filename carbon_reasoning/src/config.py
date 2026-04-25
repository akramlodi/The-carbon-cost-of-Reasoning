MODEL_ID = "google/gemma-4-e2b-it"

# Dataset
DATASET_NAME = "openai/gsm8k"
DATASET_CONFIG = "main"
TRAIN_SAMPLES = 1000
EVAL_SAMPLES = 200
SEED = 42

# Training
NUM_EPOCHS = 3
MAX_SEQ_LEN = 512
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4  # effective batch = 16
LR = 2e-4

# LoRA / QLoRA
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj"]

# QLoRA quantization
QUANT_BITS = 4
QUANT_TYPE = "nf4"
DOUBLE_QUANT = True

# Paths (Google Drive)
DRIVE_BASE = "/content/drive/MyDrive/carbon_reasoning"
CHECKPOINT_DIR = f"{DRIVE_BASE}/results/checkpoints"
EMISSIONS_DIR  = f"{DRIVE_BASE}/results/emissions"
EVAL_DIR       = f"{DRIVE_BASE}/results/eval"
RESULTS_DIR    = f"{DRIVE_BASE}/results"
