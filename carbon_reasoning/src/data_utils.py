from datasets import load_dataset
from src.config import DATASET_NAME, DATASET_CONFIG, TRAIN_SAMPLES, EVAL_SAMPLES, SEED


def load_gsm8k(train_samples=TRAIN_SAMPLES, eval_samples=EVAL_SAMPLES, seed=SEED):
    ds = load_dataset(DATASET_NAME, DATASET_CONFIG)
    train = ds["train"].shuffle(seed=seed).select(range(train_samples))
    test  = ds["test"].shuffle(seed=seed).select(range(eval_samples))
    return train, test


def format_example(example):
    """
    Formats a GSM8K example into Gemma 4 chat template with <|think|> tag.
    The full chain-of-thought is included as the training target so the model
    learns to associate math prompts with explicit reasoning steps.
    """
    question = example["question"]
    answer   = example["answer"]
    numeric  = answer.split("####")[-1].strip()

    text = (
        f"<start_of_turn>user\n"
        f"Solve the following math problem step by step.\n\n"
        f"{question}<end_of_turn>\n"
        f"<start_of_turn>model\n"
        f"<|think|>\n"
        f"{answer}\n"
        f"The answer is {numeric}.<end_of_turn>"
    )
    return {"text": text}


def prepare_dataset(tokenizer, train_samples=TRAIN_SAMPLES, eval_samples=EVAL_SAMPLES):
    train, test = load_gsm8k(train_samples, eval_samples)
    train = train.map(format_example)
    test  = test.map(format_example)
    return train, test
