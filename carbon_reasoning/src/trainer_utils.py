import os
from codecarbon import EmissionsTracker
from trl import SFTTrainer, SFTConfig
from src.config import BATCH_SIZE, GRAD_ACCUM_STEPS, LR, MAX_SEQ_LEN


def make_tracker(run_name: str, output_dir: str) -> EmissionsTracker:
    os.makedirs(output_dir, exist_ok=True)
    return EmissionsTracker(
        project_name=run_name,
        output_dir=output_dir,
        log_level="warning",
        save_to_file=True,
    )


def get_sft_config(output_dir: str, num_epochs: int = 3) -> SFTConfig:
    return SFTConfig(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LR,
        fp16=True,
        logging_steps=50,
        save_strategy="epoch",
        report_to="none",
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        # Disable eval during training to avoid skewing emissions measurement
        evaluation_strategy="no",
    )
