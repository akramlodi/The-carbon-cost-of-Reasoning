import re
import json
import os
import torch


def extract_numeric_answer(text: str):
    match = re.search(r"[Tt]he answer is\s*([\d,]+\.?\d*)", text)
    if match:
        return match.group(1).replace(",", "")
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
                do_sample=False,
                temperature=1.0,
            )
        decoded = tokenizer.decode(output[0], skip_special_tokens=True)
        predicted = extract_numeric_answer(decoded)

        is_correct = predicted == ground_truth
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


def check_reasoning_integrity(eval_results: list) -> dict:
    """
    Measures fraction of model responses that contain the <|think|> tag.
    A drop in this rate indicates fine-tuning degraded Gemma 4's native
    chain-of-thought reasoning behavior.
    """
    think_count = sum(1 for r in eval_results if "<|think|>" in r["full_output"])
    return {
        "think_tag_rate": think_count / len(eval_results),
        "think_count": think_count,
        "total": len(eval_results),
    }


def save_eval_results(run_name: str, accuracy_dict: dict, integrity_dict: dict, eval_dir: str):
    os.makedirs(eval_dir, exist_ok=True)
    output = {
        "accuracy": accuracy_dict["accuracy"],
        "n": accuracy_dict["n"],
        "reasoning_integrity": integrity_dict,
        "results": accuracy_dict["results"],
    }
    path = os.path.join(eval_dir, f"{run_name}_results.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved eval results to {path}")
    return path
