# IMPLEMENTATION PLAN: The Carbon Cost of Reasoning
## Benchmarking Energy Efficiency in Fine-Tuning Gemma 4 for Mathematical Logic

> **For Claude Code:** This plan is self-contained. The companion file `paper.md` describes the research goals and metrics. Implement exactly what is described here. All code targets **Google Colab** via the VS Code Colab extension, meaning cells map to `.ipynb` notebooks.

---

## 0. Project Structure

```
carbon_reasoning/
├── notebooks/
│   ├── 00_setup.ipynb           # Environment setup, auth, dependency install
│   ├── 01_data_prep.ipynb       # GSM8K download & preprocessing
│   ├── 02_run_full_ft.ipynb     # Experiment 1: Full Fine-Tuning
│   ├── 03_run_lora.ipynb        # Experiment 2: LoRA
│   ├── 04_run_qlora.ipynb       # Experiment 3: QLoRA
│   └── 05_analysis.ipynb        # Results aggregation, EER/REI computation, plots
├── src/
│   ├── config.py                # Central config (model name, hyperparams, paths)
│   ├── data_utils.py            # GSM8K loading, formatting, splitting
│   ├── trainer_utils.py         # Shared training loop, CodeCarbon wrapper
│   ├── eval_utils.py            # GSM8K exact-match evaluator, reasoning integrity check
│   └── metrics.py               # EER and REI calculations
├── results/
│   ├── emissions/               # CodeCarbon CSVs (one per run)
│   ├── checkpoints/             # Saved adapters / model weights
│   └── eval/                    # Per-run accuracy JSON files
└── requirements.txt
```

---

## 1. Environment Setup (`00_setup.ipynb`)

### 1.1 GPU Check Cell
```python
# Verify GPU type and log it — must be identical across all three runs
import subprocess
result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total',
                        '--format=csv,noheader'], capture_output=True, text=True)
print("GPU:", result.stdout.strip())
# IMPORTANT: Record this and use the SAME runtime for all 3 runs
```

### 1.2 Install Dependencies
```bash
pip install -q \
  transformers==4.47.0 \
  datasets \
  peft \
  bitsandbytes \
  trl \
  codecarbon \
  accelerate \
  evaluate \
  sentencepiece \
  protobuf \
  torch  # should already be present on Colab
```

### 1.3 Hugging Face Auth
```python
from huggingface_hub import login
# Gemma 4 is gated — user must have accepted terms at hf.co/google/gemma-4-e2b-it
login()  # will prompt for HF token
```

### 1.4 Google Drive Mount (for persistence)
```python
from google.colab import drive
drive.mount('/content/drive')
# All results/ and checkpoints/ will be written here so they survive runtime resets
RESULTS_DIR = "/content/drive/MyDrive/carbon_reasoning/results"
```

---

## 2. Central Config (`src/config.py`)

```python
MODEL_ID = "google/gemma-4-e2b-it"   # 2B instruction-tuned Gemma 4 (Effective)

# Training
DATASET_NAME = "openai/gsm8k"
DATASET_CONFIG = "main"
TRAIN_SAMPLES = 1000                  # subset size per paper spec
EVAL_SAMPLES = 200                    # from test split
NUM_EPOCHS = 3
MAX_SEQ_LEN = 512
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4                  # effective batch = 16
LR = 2e-4

# LoRA / QLoRA
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj"]   # Q, K, V per paper spec

# QLoRA quantization
QUANT_BITS = 4
QUANT_TYPE = "nf4"                    # NF4 as per paper spec
DOUBLE_QUANT = True

# Paths
CHECKPOINT_DIR = "/content/drive/MyDrive/carbon_reasoning/results/checkpoints"
EMISSIONS_DIR  = "/content/drive/MyDrive/carbon_reasoning/results/emissions"
EVAL_DIR       = "/content/drive/MyDrive/carbon_reasoning/results/eval"
```

---

## 3. Data Preparation (`01_data_prep.ipynb` + `src/data_utils.py`)

### 3.1 Load GSM8K
```python
from datasets import load_dataset

def load_gsm8k(train_samples=1000, eval_samples=200, seed=42):
    ds = load_dataset("openai/gsm8k", "main")
    train = ds["train"].shuffle(seed=seed).select(range(train_samples))
    test  = ds["test"].shuffle(seed=seed).select(range(eval_samples))
    return train, test
```

### 3.2 Prompt Formatter
Format each example so Gemma 4's `<|think|>` tag is elicited.

```python
def format_example(example):
    """
    Returns a dict with 'text' key containing the full prompt+answer string.
    The <|think|> tag is included in the target so the model learns to reason.
    """
    question = example["question"]
    answer   = example["answer"]   # GSM8K answers are strings like "#### 42"

    # Extract numeric answer
    numeric = answer.split("####")[-1].strip()

    prompt = (
        f"<start_of_turn>user\n"
        f"Solve the following math problem step by step.\n\n"
        f"{question}<end_of_turn>\n"
        f"<start_of_turn>model\n"
        f"<|think|>\n"
        f"{answer}\n"          # full chain-of-thought included as training target
        f"The answer is {numeric}.<end_of_turn>"
    )
    return {"text": prompt}
```

### 3.3 Apply & Tokenize
```python
def prepare_dataset(tokenizer, train_samples=1000, eval_samples=200):
    train, test = load_gsm8k(train_samples, eval_samples)
    train = train.map(format_example)
    test  = test.map(format_example)
    return train, test
```

---

## 4. Shared Training Utilities (`src/trainer_utils.py`)

### 4.1 CodeCarbon Wrapper
```python
from codecarbon import EmissionsTracker
import os

def make_tracker(run_name: str, output_dir: str) -> EmissionsTracker:
    os.makedirs(output_dir, exist_ok=True)
    return EmissionsTracker(
        project_name=run_name,
        output_dir=output_dir,
        log_level="warning",
        save_to_file=True,
        # Let codecarbon auto-detect location for CO2 intensity
    )
```

### 4.2 Shared SFTTrainer Config
```python
from trl import SFTTrainer, SFTConfig

def get_sft_config(output_dir: str, num_epochs: int = 3) -> SFTConfig:
    return SFTConfig(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LR,
        fp16=True,                   # use fp16 for FFT and LoRA; bf16 if A100
        logging_steps=50,
        save_strategy="epoch",
        report_to="none",            # no wandb
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
    )
```

---

## 5. Experiment 1 — Full Fine-Tuning (`02_run_full_ft.ipynb`)

### Notes
- Requires 8-bit loading via `bitsandbytes` to fit 2B model on T4 (16GB).
- No PEFT adapters — all parameters updated.

### Implementation
```python
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from src.config import *
from src.data_utils import prepare_dataset
from src.trainer_utils import make_tracker, get_sft_config
from trl import SFTTrainer
import torch

RUN_NAME = "full_ft"

# 1. Load model in 8-bit for memory efficiency
bnb_config = BitsAndBytesConfig(load_in_8bit=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
)
model.config.use_cache = False

# 2. Data
train_ds, _ = prepare_dataset(tokenizer)

# 3. Start emissions tracker
tracker = make_tracker(RUN_NAME, EMISSIONS_DIR)
tracker.start()

# 4. Train
trainer = SFTTrainer(
    model=model,
    train_dataset=train_ds,
    args=get_sft_config(f"{CHECKPOINT_DIR}/{RUN_NAME}"),
)
trainer.train()

# 5. Stop tracker — writes emissions.csv
emissions = tracker.stop()
print(f"[{RUN_NAME}] Emissions: {emissions:.4f} kg CO2eq")

# 6. Save model
trainer.save_model(f"{CHECKPOINT_DIR}/{RUN_NAME}/final")
```

---

## 6. Experiment 2 — LoRA (`03_run_lora.ipynb`)

```python
from peft import LoraConfig, get_peft_model, TaskType
from src.config import *

RUN_NAME = "lora"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    torch_dtype=torch.float16,
)
model.config.use_cache = False

# Apply LoRA
lora_config = LoraConfig(
    r=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    target_modules=TARGET_MODULES,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()   # sanity check: should be ~0.5% of total

train_ds, _ = prepare_dataset(tokenizer)

tracker = make_tracker(RUN_NAME, EMISSIONS_DIR)
tracker.start()

trainer = SFTTrainer(
    model=model,
    train_dataset=train_ds,
    args=get_sft_config(f"{CHECKPOINT_DIR}/{RUN_NAME}"),
)
trainer.train()

emissions = tracker.stop()
print(f"[{RUN_NAME}] Emissions: {emissions:.4f} kg CO2eq")

model.save_pretrained(f"{CHECKPOINT_DIR}/{RUN_NAME}/final")
tokenizer.save_pretrained(f"{CHECKPOINT_DIR}/{RUN_NAME}/final")
```

---

## 7. Experiment 3 — QLoRA (`04_run_qlora.ipynb`)

```python
from transformers import BitsAndBytesConfig
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model, TaskType
from src.config import *

RUN_NAME = "qlora"

# 4-bit NF4 quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type=QUANT_TYPE,           # "nf4"
    bnb_4bit_use_double_quant=DOUBLE_QUANT,
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    target_modules=TARGET_MODULES,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

train_ds, _ = prepare_dataset(tokenizer)

tracker = make_tracker(RUN_NAME, EMISSIONS_DIR)
tracker.start()

trainer = SFTTrainer(
    model=model,
    train_dataset=train_ds,
    args=get_sft_config(f"{CHECKPOINT_DIR}/{RUN_NAME}"),
)
trainer.train()

emissions = tracker.stop()
print(f"[{RUN_NAME}] Emissions: {emissions:.4f} kg CO2eq")

model.save_pretrained(f"{CHECKPOINT_DIR}/{RUN_NAME}/final")
tokenizer.save_pretrained(f"{CHECKPOINT_DIR}/{RUN_NAME}/final")
```

---

## 8. Evaluation (`src/eval_utils.py`)

### 8.1 GSM8K Exact-Match Accuracy

```python
import re
import json

def extract_numeric_answer(text: str) -> str | None:
    """Extract the final numeric answer from model output or GSM8K ground truth."""
    # Look for 'The answer is X' pattern first
    match = re.search(r"[Tt]he answer is\s*([\d,]+\.?\d*)", text)
    if match:
        return match.group(1).replace(",", "")
    # Fall back to #### pattern
    match = re.search(r"####\s*([\d,]+\.?\d*)", text)
    if match:
        return match.group(1).replace(",", "")
    return None

def evaluate_accuracy(model, tokenizer, test_dataset, max_new_tokens=256) -> dict:
    model.eval()
    correct = 0
    results = []

    for example in test_dataset:
        question = example["question"]
        ground_truth = extract_numeric_answer(example["answer"])

        prompt = (
            f"<start_of_turn>user\n"
            f"Solve the following math problem step by step.\n\n"
            f"{question}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,         # greedy for reproducibility
                temperature=1.0,
            )
        decoded = tokenizer.decode(output[0], skip_special_tokens=True)
        predicted = extract_numeric_answer(decoded)

        is_correct = (predicted == ground_truth)
        correct += int(is_correct)
        results.append({
            "question": question,
            "ground_truth": ground_truth,
            "predicted": predicted,
            "correct": is_correct,
            "full_output": decoded,
        })

    accuracy = correct / len(test_dataset)
    return {"accuracy": accuracy, "n": len(test_dataset), "results": results}
```

### 8.2 Reasoning Integrity Check

```python
def check_reasoning_integrity(eval_results: list[dict]) -> dict:
    """
    Qualitative check: does the model still emit <|think|> tags?
    Returns fraction of responses that contain the tag.
    """
    think_count = sum(
        1 for r in eval_results if "<|think|>" in r["full_output"]
    )
    return {
        "think_tag_rate": think_count / len(eval_results),
        "think_count": think_count,
        "total": len(eval_results),
    }
```

---

## 9. Metrics (`src/metrics.py`)

```python
def compute_eer(accuracy_improvement_pct: float, total_energy_kwh: float) -> float:
    """
    Energy Efficiency Ratio (EER) — the paper's "star metric".
    EER = % Accuracy Improvement / Total Energy (kWh)
    
    accuracy_improvement_pct: absolute percentage point improvement over baseline
    total_energy_kwh: total energy consumed during training
    """
    if total_energy_kwh == 0:
        return float("inf")
    return accuracy_improvement_pct / total_energy_kwh


def compute_rei(accuracy: float, energy_kwh: float, think_tag_rate: float) -> float:
    """
    Reasoning Efficiency Index (REI) — composite metric introduced in the paper.
    Incorporates reasoning integrity alongside accuracy and energy.
    
    Formula: REI = (accuracy * think_tag_rate) / energy_kwh
    
    This penalizes models that gain accuracy by abandoning the <|think|> reasoning chain.
    """
    if energy_kwh == 0:
        return float("inf")
    return (accuracy * think_tag_rate) / energy_kwh
```

---

## 10. Analysis & Visualization (`05_analysis.ipynb`)

### 10.1 Load All Results
```python
import pandas as pd
import glob
import json

# Load emissions CSVs
emissions_files = glob.glob(f"{EMISSIONS_DIR}/*.csv")
emissions_df = pd.concat([pd.read_csv(f) for f in emissions_files])

# Load eval JSONs
runs = ["full_ft", "lora", "qlora"]
eval_data = {}
for run in runs:
    with open(f"{EVAL_DIR}/{run}_results.json") as f:
        eval_data[run] = json.load(f)
```

### 10.2 Build Summary Table
```python
# Baseline: zero-shot accuracy of untuned Gemma 4 on same 200-sample test set
BASELINE_ACCURACY = 0.XX   # fill in after running baseline eval

summary = []
for run in runs:
    e = emissions_df[emissions_df["project_name"] == run].iloc[-1]
    ev = eval_data[run]
    acc_improvement = (ev["accuracy"] - BASELINE_ACCURACY) * 100
    eer = compute_eer(acc_improvement, e["energy_consumed"])
    rei = compute_rei(ev["accuracy"], e["energy_consumed"],
                      ev["reasoning_integrity"]["think_tag_rate"])
    summary.append({
        "Run": run,
        "Accuracy (%)": round(ev["accuracy"] * 100, 2),
        "Acc Improvement (pp)": round(acc_improvement, 2),
        "Energy (kWh)": round(e["energy_consumed"], 4),
        "CO2 (kg)": round(e["emissions"], 5),
        "Avg Power (W)": round(e["cpu_power"] + e["gpu_power"], 2),
        "Duration (min)": round(e["duration"] / 60, 1),
        "Think Tag Rate (%)": round(ev["reasoning_integrity"]["think_tag_rate"] * 100, 1),
        "EER": round(eer, 3),
        "REI": round(rei, 4),
    })

summary_df = pd.DataFrame(summary)
print(summary_df.to_markdown(index=False))
```

### 10.3 Plots (Matplotlib)
Generate four plots and save as PNGs:

1. **Bar chart** — Accuracy vs. Energy (kWh) per run (dual-axis)
2. **Scatter plot** — EER vs. CO₂ emissions, with REI as point size
3. **Line chart** — Training loss curves (from trainer logs) for all three runs
4. **Bar chart** — Think-tag retention rate (%) per run

```python
import matplotlib.pyplot as plt

# Plot 1: Accuracy vs Energy
fig, ax1 = plt.subplots(figsize=(8, 5))
ax2 = ax1.twinx()
x = summary_df["Run"]
ax1.bar(x, summary_df["Accuracy (%)"], alpha=0.7, color="steelblue", label="Accuracy (%)")
ax2.plot(x, summary_df["Energy (kWh)"], "ro-", linewidth=2, label="Energy (kWh)")
ax1.set_ylabel("Accuracy (%)")
ax2.set_ylabel("Energy (kWh)", color="red")
ax1.set_title("Accuracy vs. Energy Consumption by Fine-Tuning Strategy")
fig.tight_layout()
plt.savefig(f"{RESULTS_DIR}/plot_accuracy_vs_energy.png", dpi=150)
plt.show()

# (implement plots 2-4 similarly)
```

---

## 11. Baseline Evaluation (Run Before Training)

Before any fine-tuning, evaluate the **unmodified** `gemma-4-e2b-it` on the same 200-sample test set. This gives you the baseline accuracy needed to compute `accuracy_improvement_pct` in the EER formula.

```python
# In 00_setup.ipynb or a dedicated 00b_baseline.ipynb cell
baseline_results = evaluate_accuracy(base_model, tokenizer, test_dataset)
baseline_acc = baseline_results["accuracy"]
print(f"Baseline accuracy (zero-shot): {baseline_acc:.2%}")
# Save this value into config or a baseline.json file
```

---

## 12. End-to-End Execution Order

| Step | Notebook | Key Output |
|------|----------|------------|
| 1 | `00_setup.ipynb` | Installed deps, HF login, Drive mount |
| 2 | `01_data_prep.ipynb` | Formatted train/test datasets cached to Drive |
| 3 | `00_setup.ipynb` (baseline cell) | `baseline_accuracy` value |
| 4 | `02_run_full_ft.ipynb` | Checkpoint + `full_ft` emissions CSV |
| 5 | Run eval cell in `02_...` | `full_ft_results.json` |
| 6 | `03_run_lora.ipynb` | Adapter + `lora` emissions CSV |
| 7 | Run eval cell in `03_...` | `lora_results.json` |
| 8 | `04_run_qlora.ipynb` | Adapter + `qlora` emissions CSV |
| 9 | Run eval cell in `04_...` | `qlora_results.json` |
| 10 | `05_analysis.ipynb` | Summary table + 4 plots |

---

## 13. Critical Implementation Notes for Claude Code

1. **Same GPU runtime** — The user must manually confirm the same GPU type (T4 or L4) before each training run. Add an assertion cell at the top of each training notebook that reads `nvidia-smi` and prints the GPU model. Warn if it differs from a stored value.

2. **CodeCarbon auto-detection** — CodeCarbon tries to detect the cloud provider region to look up CO₂ intensity. On Google Colab it may fall back to a global average. This is acceptable and should be noted in the analysis notebook.

3. **Memory management** — Between runs, call `del model; import gc; gc.collect(); torch.cuda.empty_cache()` before loading the next model.

4. **Gemma 4 tokenizer** — Gemma 4 uses a `<start_of_turn>` / `<end_of_turn>` chat template. Always use `tokenizer.apply_chat_template()` if available, or the manual format shown above.

5. **`<|think|>` tag** — This is Gemma 4's native reasoning token. Include it explicitly in the training target string so the model learns to associate math reasoning prompts with thinking steps. The reasoning integrity check in `eval_utils.py` measures whether tuning preserves this behavior.

6. **Reproducibility seed** — Set `transformers.set_seed(42)` and `torch.manual_seed(42)` at the top of each training notebook.

7. **bitsandbytes on Colab** — `bitsandbytes` may need `!pip install bitsandbytes --upgrade` and a runtime restart on some Colab versions. Add a post-install check cell.

8. **Eval during training** — Do NOT enable `evaluation_strategy` in `SFTConfig` during training runs, as this would consume extra energy and skew the emissions measurement. Evaluate separately after `tracker.stop()`.

9. **Results persistence** — Always write eval results to Google Drive immediately after evaluation. Colab runtimes disconnect, and in-memory results will be lost.

10. **Paper metrics location** — EER and REI are defined in `paper.md` Section 3 and re-formalized in `src/metrics.py`. The `REI` formula (accuracy × think_tag_rate / energy) is an extension introduced here; document this clearly in the analysis notebook.
