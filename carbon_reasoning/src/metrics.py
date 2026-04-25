def compute_eer(accuracy_improvement_pct: float, total_energy_kwh: float) -> float:
    """
    Energy Efficiency Ratio (EER) — paper's primary metric.
    EER = % Accuracy Improvement / Total Energy (kWh)

    Higher EER means more accuracy gain per unit of energy expended.
    """
    if total_energy_kwh == 0:
        return float("inf")
    return accuracy_improvement_pct / total_energy_kwh


def compute_rei(accuracy: float, energy_kwh: float, think_tag_rate: float) -> float:
    """
    Reasoning Efficiency Index (REI) — composite metric introduced in this paper.
    REI = (accuracy * think_tag_rate) / energy_kwh

    Penalizes methods that improve accuracy by abandoning the <|think|> reasoning
    chain, capturing the trade-off between correctness, reasoning integrity, and
    energy cost.
    """
    if energy_kwh == 0:
        return float("inf")
    return (accuracy * think_tag_rate) / energy_kwh
