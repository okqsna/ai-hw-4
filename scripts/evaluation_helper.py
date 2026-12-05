import json
import re
from decimal import Decimal
from fractions import Fraction
import pandas as pd

def normalize_answer(value):
    value = str(value).strip().replace("−", "-").replace(",", ".")
    value = re.sub(r"\s*/\s*", "/", value)

    if re.fullmatch(r"[+-]?(?:\d+/\d+|\d+(?:\.\d+)?)", value) is None:
        return None

    if "/" in value:
        return str(Fraction(value))

    number = Decimal(value)
    text = format(number, "f")

    if "." in text:
        text = text.rstrip("0").rstrip(".")

    return "0" if number == 0 else text


def extract_answer(response):
    text = str(response).strip().replace("**", "").replace("`", "")
    answers = re.findall(r"(?im)^[ \t]*Відповідь[ \t]*:[ \t]*(.*?)[ \t]*$", text)

    return normalize_answer(answers[-1] if answers else text)


def error_details(row):
    prediction = row["predicted_answer"]
    reference = row["correct_answer"]

    if row["correct_prediction"]:
        return "correct", []

    if pd.isna(prediction):
        return "extraction_failed", []

    if Fraction(prediction) == Fraction(reference):
        return "representation_mismatch", []

    errors = row["typical_errors"]
    if isinstance(errors, str):
        errors = json.loads(errors)

    matches = sorted({error["id"] for error in errors if normalize_answer(error["value"]) == prediction})

    return "expected_typical_error" if matches else "other_error", matches

def evaluate_predictions(data):
    results = data.copy()

    results["correct_answer"] = results["answer"].map(normalize_answer)
    results["predicted_answer"] = results["raw_output"].map(extract_answer)

    results["correct_prediction"] = (results["predicted_answer"].notna() & results["predicted_answer"].eq(results["correct_answer"]))

    def error_details(row):
        prediction = row["predicted_answer"]
        reference = row["correct_answer"]

        if row["correct_prediction"]:
            return "correct", []

        if pd.isna(prediction):
            return "extraction_failed", []

        if Fraction(prediction) == Fraction(reference):
            return "representation_mismatch", []

        errors = row["typical_errors"]
        if isinstance(errors, str):
            errors = json.loads(errors)

        matches = sorted({error["id"] for error in errors if normalize_answer(error["value"]) == prediction})
        category = "expected_typical_error" if matches else "other_error"
        return category, matches

    details = results.apply(error_details, axis=1).tolist()
    results["error_type"] = [category for category, _ in details]
    results["matched_typical_errors"] = [matches for _, matches in details]

    return results


def evaluate_predictions(data):
    results = data.copy()

    results["correct_answer"] = results["answer"].map(normalize_answer)
    results["predicted_answer"] = results["raw_output"].map(extract_answer)

    if results["correct_answer"].isna().any():
        raise ValueError("Some reference answers could not be normalized")

    results["correct_prediction"] = (results["predicted_answer"].notna() & results["predicted_answer"].eq(results["correct_answer"]))
    results[["error_type", "matched_typical_errors"]] = results.apply(error_details, axis=1, result_type="expand")

    return results

def accuracy_summary(data, group_by=("model", "strategy")):
    summary = (data.groupby(list(group_by)).agg(
        n_problems=("correct_prediction", "size"),
        n_correct=("correct_prediction", "sum"),
        accuracy=("correct_prediction", "mean")).reset_index())

    summary["accuracy"] = (summary["accuracy"] * 100).round(2)

    return summary