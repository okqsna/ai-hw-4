import json
import re
import pandas as pd
from decimal import Decimal
from fractions import Fraction

def equal_fractions(prediction, reference):
    """
    Checks whether two answers represent the same numerical value.
    """
    if pd.isna(prediction) or pd.isna(reference):
        return False

    try:
        return Fraction(prediction) == Fraction(reference)
    except (ValueError, ZeroDivisionError):
        return False


def normalize_answer(value):
    """
    Normalizes decimal, integer or fraction answer into a consistent string.
    """
    value = str(value).strip().replace("−", "-").replace(",", ".")
    value = re.sub(r"\s*/\s*", "/", value)

    if re.fullmatch(r"[+-]?(?:\d+/\d+|\d+(?:\.\d+)?)", value) is None:
        return None

    if "/" in value:
        try:
            return str(Fraction(value))
        except (ValueError, ZeroDivisionError):
            return None

    number = Decimal(value)
    text = format(number, "f")

    if "." in text:
        text = text.rstrip("0").rstrip(".")

    return "0" if number == 0 else text

def normalize_statements(statements):
    """
    Normalizes statement capitalization and whitespace for text comparisons.
    """
    return (statements.astype("string").str.casefold().str.replace(r"\s+", " ", regex=True).str.strip())

def extract_answer(response):
    """
    Extracts and normalizes the answer after the last 'Відповідь:' flag
    or the full response when no flag is present.
    """
    text = str(response).strip().replace("**", "").replace("`", "")
    flags = list(re.finditer(r"(?i)(?<!\w)відповідь[ \t]*:[ \t]*", text))

    if flags:
        remaining = text[flags[-1].end():]
        candidate = remaining.splitlines()[0] if remaining else ""
    else:
        candidate = text

    candidate = candidate.strip()
    candidate = re.sub(r"(?<=\d)[.!?;]$", "", candidate)

    return normalize_answer(candidate)


def error_details(row):
    """
    Classifies a prediction and returns the matching typical error IDs.
    """

    prediction = row["predicted_answer"]
    reference = row["correct_answer"]

    if row["correct_prediction"]:
        return "correct", []

    if pd.isna(prediction):
        return "extraction_failed", []

    if equal_fractions(prediction, reference):
        return "representation_mismatch", []

    errors = row["typical_errors"]

    if isinstance(errors, str):
        errors = json.loads(errors)

    matches = sorted({error["id"] for error in errors if normalize_answer(error["value"]) == prediction})
    return "expected_typical_error" if matches else "other_error", matches


def evaluate_predictions(data):
    """
    Normalizes reference and predicted answers, checks correctness
    and classifies prediction errors.
    """
    results = data.copy()

    results["correct_answer"] = results["answer"].map(normalize_answer)
    results["predicted_answer"] = results["raw_output"].map(extract_answer)

    if results["correct_answer"].isna().any():
        raise ValueError("Some reference answers could not be normalized")
    
    results["correct_prediction"] = (results["predicted_answer"].notna() & results["predicted_answer"].eq(results["correct_answer"]))
    results["numerically_correct"] = [equal_fractions(prediction, reference) for prediction, reference in zip(results["predicted_answer"], results["correct_answer"])]
    results[["error_type", "matched_typical_errors"]] = results.apply(error_details, axis=1, result_type="expand")

    return results

def accuracy_summary(data, group_by=("model", "strategy")):
    """
    Summarizes problem counts, correct predictions 
    and percentage accuracy for each group.
    """
    summary = (data.groupby(list(group_by)).agg(
        n_problems=("correct_prediction", "size"),
        n_correct=("correct_prediction", "sum"),
        accuracy=("correct_prediction", "mean")).reset_index())

    summary["accuracy"] = (summary["accuracy"] * 100).round(2)

    return summary