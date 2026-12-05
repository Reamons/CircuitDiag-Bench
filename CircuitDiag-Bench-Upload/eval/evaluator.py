"""
CircuitDiag-Bench Automated Evaluator
100% deterministic, objective multiple-choice grading and diagnostic analytics
for hardware & embedded systems fault-diagnosis benchmarks.
"""

import re
from collections import Counter
from typing import Dict, Any, List, Optional


SYSTEM_PROMPT = (
    "You are an expert electrical and computer engineering lab technician. "
    "Analyze the circuit setup, expected behavior, and observed lab bench readings carefully. "
    "Start your response on the VERY FIRST LINE with:\n"
    "FINAL ANSWER: X\n"
    "where X is strictly one letter (A, B, C, or D), followed by a concise 2-sentence technical explanation."
)


def format_prompt(item: Dict[str, Any]) -> str:
    """Formats a benchmark item into a clean standardized evaluation prompt."""
    opts = item["options"]
    return (
        f"Circuit / System Setup:\n{item['circuit_description']}\n\n"
        f"Schematic:\n{item['schematic']}\n\n"
        f"Expected Normal Behavior:\n{item['expected_behavior']}\n\n"
        f"Observed Lab Readings:\n{item['observed_readings']}\n\n"
        f"Question:\n{item['question']}\n\n"
        f"Options:\n"
        f"A) {opts['A']}\n"
        f"B) {opts['B']}\n"
        f"C) {opts['C']}\n"
        f"D) {opts['D']}\n\n"
        f"Respond starting with 'FINAL ANSWER: X' (A, B, C, or D) on the first line, then briefly explain why."
    )


def extract_choice(response_text: str) -> Optional[str]:
    """
    Deterministically extracts the model's selected option (A, B, C, or D)
    from a free-form LLM response. Returns None if no clear choice is found.
    """
    if not response_text or not response_text.strip():
        return None

    # Strip any <think>...</think> blocks if present
    text = re.sub(r"<think>.*?</think>", "", response_text, flags=re.DOTALL | re.IGNORECASE).strip()
    if not text:
        text = response_text.strip()

    # 1. Strict match on requested format: FINAL ANSWER: X
    matches = re.findall(
        r"final\s*answer\s*[:=\-]?\s*[\*\(\[\s]*([ABCD])\b",
        text,
        flags=re.IGNORECASE,
    )
    if matches:
        return matches[-1].upper()

    # 2. Match explicit "Answer: X" / "option **D**" / "choice is B"
    matches = re.findall(
        r"(?:correct\s+)?(?:answer|option|choice)\s*(?:is|:|=)?\s*[\*\(\[\s]*([ABCD])\b",
        text,
        flags=re.IGNORECASE,
    )
    if matches:
        return matches[-1].upper()

    # 3. Leading option line like "B) ..." or "**B.**"
    for ln in text.splitlines()[:5]:
        ln_s = ln.strip()
        m = re.match(r"^[\*\(\[]*([ABCD])[\*\)\]\.]+(?:\s|$)", ln_s)
        if m:
            return m.group(1).upper()

    # 4. Single bare letter response
    m = re.match(r"^\s*[\(\[\*]*([ABCD])[\)\]\.\*]*\s*$", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()

    # 5. Last non-empty line trailing letter
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        last_line = lines[-1]
        m = re.search(r"\b([ABCD])\s*[\.\)]?\s*$", last_line)
        if m:
            return m.group(1).upper()

    return None


def evaluate_single(item: Dict[str, Any], response_text: str, latency_s: float = 0.0) -> Dict[str, Any]:
    """Grades a single model response against the verified ground truth."""
    predicted = extract_choice(response_text)
    correct_opt = item["correct_option"].upper()
    is_valid = predicted in {"A", "B", "C", "D"}
    is_correct = is_valid and (predicted == correct_opt)

    return {
        "id": item["id"],
        "category": item["category"],
        "difficulty": item["difficulty"],
        "fault_type": item["fault_type"],
        "correct_option": correct_opt,
        "predicted_option": predicted if is_valid else "INVALID",
        "is_correct": is_correct,
        "format_valid": is_valid,
        "latency_s": round(float(latency_s), 3),
        "raw_response": response_text,
    }


def compute_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregates overall, category-wise, difficulty-wise, and bias metrics."""
    total = len(records)
    if total == 0:
        return {}

    correct = sum(1 for r in records if r["is_correct"])
    valid = sum(1 for r in records if r["format_valid"])
    avg_latency = sum(r.get("latency_s", 0.0) for r in records) / total

    # Category breakdown
    by_cat: Dict[str, List[bool]] = {}
    for r in records:
        by_cat.setdefault(r["category"], []).append(r["is_correct"])
    category_accuracy = {
        cat: round(sum(vals) / len(vals) * 100.0, 2)
        for cat, vals in by_cat.items()
    }

    # Difficulty breakdown
    by_diff: Dict[str, List[bool]] = {}
    for r in records:
        by_diff.setdefault(r["difficulty"], []).append(r["is_correct"])
    difficulty_accuracy = {
        diff: round(sum(vals) / len(vals) * 100.0, 2)
        for diff in ["Easy", "Medium", "Hard"]
        if diff in by_diff
        for vals in [by_diff[diff]]
    }

    # Predicted option distribution (checks positional bias)
    pred_dist = Counter(r["predicted_option"] for r in records)
    option_distribution = {k: pred_dist.get(k, 0) for k in ["A", "B", "C", "D", "INVALID"]}

    return {
        "total_items": total,
        "correct_count": correct,
        "accuracy": round(correct / total * 100.0, 2),
        "format_compliance": round(valid / total * 100.0, 2),
        "avg_latency_s": round(avg_latency, 3),
        "category_accuracy": category_accuracy,
        "difficulty_accuracy": difficulty_accuracy,
        "option_distribution": option_distribution,
    }
