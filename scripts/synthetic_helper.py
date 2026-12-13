import math
import random
import re
import pandas as pd

from decimal import Decimal
from fractions import Fraction
from scripts.evaluation_helper import normalize_answer

def _example(skill, statement, answer, steps):
    """
    Builds a problem record with a normalized answer and worked solution.
    """
    answer = normalize_answer(str(answer))
    return {"skill": skill, "statement": statement,
            "answer": answer, "solution": f"{steps}\n\nВідповідь: {answer}"}

def generate_rounding(rng):
    """
    Generates a rounding problem with a step-by-step solution.

    Includes numbers near the rounding boundary and rounds halfway values up.
    """
    place = rng.choice([10, 100, 1000, 10000])
    max_whole = max(9, 999999 // place - 1)
    whole = rng.randint(1, max_whole)
    halfway = place // 2

    remainder = rng.choice([0, halfway - 1, halfway, halfway + 1, place - 1, rng.randrange(place)])
    number = whole * place + remainder
    round_up = remainder >= halfway
    answer = (whole + int(round_up)) * place

    place_labels = {10: "десятків", 100: "сотень", 1000: "тисяч", 10000: "десятків тисяч"}
    label = place_labels[place]

    next_digit = number // (place // 10) % 10
    comparison = ">=" if round_up else "<"
    direction = "вгору" if round_up else "вниз"

    statement = f"Округли число {number} до {label}."
    steps = (f"Цифра наступного розряду — {next_digit}.\n"
             f"{number} = {whole} × {place} + {remainder}.\n"
             f"Половина одиниці округлення — {halfway}. "
             f"Оскільки {remainder} {comparison} {halfway}, "
             f"округлюємо {direction}.\n"
             f"Отримуємо {answer}.")
    return _example("N-ROUND", statement, answer, steps)


def generate_gcd(rng):
    """
    Generates a greatest common divisor problem with Euclidean-algorithm steps.

    Constructs two positive integers using a shared factor, then records
    successive divisions until the remainder is zero.
    """
    factor = rng.randint(1, 16)
    a = factor * rng.randint(1, 20)
    b = factor * rng.randint(1, 20)

    left, right = max(a, b), min(a, b)
    divisions = []

    while right:
        quotient, remainder = divmod(left, right)
        divisions.append(f"{left} = {right} × {quotient} + {remainder}.")
        left, right = right, remainder

    answer = math.gcd(a, b)
    statement = f"Знайди найбільший спільний дільник чисел {a} і {b}."
    steps = "Застосуємо алгоритм Евкліда:\n" + "\n".join(divisions) + f"\nОстанній ненульовий дільник — {answer}."

    return _example("N-GCD", statement, answer, steps)

def generate_mixed_fraction(rng):
    """
    Generates a question about the whole or fractional part of an improper fraction.

    Constructs the numerator from a whole part and a remainder, then randomly
    asks for either part. A zero remainder is allowed.
    """
    denominator = rng.randint(2, 30)
    whole = rng.randint(1, 25)
    remainder = rng.randrange(denominator)
    numerator = whole * denominator + remainder

    steps = (f"{numerator} = {denominator} × {whole} + {remainder}.\n"
             f"Ціла частина — {whole}, остача — {remainder}.")
    ask_whole = rng.choice([True, False])

    if ask_whole:
        statement = (f"Виділи цілу частину неправильного дробу "
                     f"{numerator}/{denominator}.")
        answer = whole
        steps += f"\nПотрібно назвати цілу частину: {whole}."

    else:
        statement = (f"Запиши неправильний дріб {numerator}/{denominator} "
                     "мішаним числом. Яка в нього дробова частина?")
        answer = Fraction(remainder, denominator)
        steps += (f"\nДробова частина: "
                  f"{remainder}/{denominator} = {answer}.")

    return _example("F-MIXED", statement, answer, steps)

def generate_decimal(rng):
    """
    Generates multiplication or division by 10, 100, or 1000.

    Samples either integer division with a fraction answer or a decimal
    operation with a decimal answer. Uses exact arithmetic for both branches.
    """
    power = rng.choice([10, 100, 1000])
    scale = rng.choice([10, 100, 1000])
    numerator = rng.randint(1, 9999)
    integer_division = rng.choice([True, False])

    if integer_division:
        number = rng.randint(1, 999)
        answer = Fraction(number, power)

        statement = f"Обчисли: {number} : {power}"
        steps = (f"Ділення запишемо дробом: {number}/{power}.\n"
                 f"Скорочуємо на НСД {math.gcd(number, power)}.\n"
                 f"Отримуємо {answer}.")

        return _example("D-MUL10", statement, answer, steps)

    if numerator % scale == 0:
        numerator += 1

    number = Decimal(numerator) / Decimal(scale)
    number_text = normalize_answer(format(number, "f"))

    multiply = rng.choice([True, False])
    result = number * power if multiply else number / power
    answer = normalize_answer(format(result, "f"))

    symbol = "×" if multiply else ":"
    direction = "вправо" if multiply else "вліво"
    positions = {10: 1, 100: 2, 1000: 3}[power]

    statement = (f"Обчисли: {number_text.replace('.', ',')} {symbol} {power}")
    steps = (f"Переносимо кому {direction} на {positions} розряди.\n"
             f"{number_text} {symbol} {power} = {answer}.")

    return _example("D-MUL10", statement, answer, steps)

def generate_synthetic(counts, excluded_statements=(), seed=7042):
    """
    Generates the requested number of unique problems for each skill.
    """
    rng = random.Random(seed)
    generators = {"N-ROUND": generate_rounding, "N-GCD": generate_gcd, "F-MIXED": generate_mixed_fraction, "D-MUL10": generate_decimal}
    seen = set(excluded_statements)
    rows = []

    for skill, count in counts.items():
        accepted, attempts = 0, 0

        while accepted < count:
            attempts += 1
            example = generators[skill](rng)

            if example["statement"] in seen:
                continue

            seen.add(example["statement"])
            rows.append(example)
            accepted += 1

    return pd.DataFrame(rows, columns=["skill", "statement", "answer", "solution"])


def normalize_statement(statement):
    """
    Normalizes case, whitespace, and minus signs for statement matching.
    """
    if pd.isna(statement):
        return None

    text = " ".join(str(statement).casefold().replace("−", "-").split())
    return text or None


def problem_key(skill, statement):
    """
    Builds a key from the problem's numbers and operation for duplicate matching.
    """
    text = normalize_statement(statement)

    if pd.isna(skill) or text is None:
        return None

    numbers = re.findall(r"[+-]?\d+(?:[.,]\d+)?", text)

    if skill == "N-ROUND":
        if len(numbers) != 1 or not numbers[0].isdigit():
            return None

        places = {"сотень тисяч": 100000, "десятків тисяч": 10000, "мільйонів": 1000000,
                  "тисяч": 1000, "сотень": 100, "десятків": 10, "одиниць": 1}

        for label, place in places.items():
            if label in text:
                return skill, int(numbers[0]), place

    elif skill == "N-GCD":
        if len(numbers) != 2 or not all(value.isdigit() for value in numbers):
            return None

        return skill, tuple(sorted(map(int, numbers)))

    elif skill == "F-MIXED":
        fraction = re.search(r"(?<![\d-])(\d+)\s*/\s*(\d+)", text)

        if fraction is None:
            return None

        numerator, denominator = map(int, fraction.groups())

        if denominator == 0:
            return None

        if re.search(r"дробов\w*\s+частин", text):
            part = "fraction"
        elif re.search(r"ціл\w*\s+частин", text):
            part = "whole"
        else:
            return None

        return skill, numerator, denominator, part

    elif skill == "D-MUL10":
        expression = re.search(r"([+-]?\d+(?:[.,]\d+)?)\s*([×*·:÷/])\s*"
                               r"([+-]?\d+(?:[.,]\d+)?)", text)

        if expression is None:
            return None

        left_text, operator, right_text = expression.groups()
        left = Fraction(left_text.replace(",", "."))
        right = Fraction(right_text.replace(",", "."))

        if operator in "×*·":
            return skill, "multiply", tuple(sorted((left, right)))

        if right != 0:
            return skill, "divide", left, right

    return None


def add_matching_columns(data):
    """
    Adds normalized text and problem keys for overlap matching.
    """
    prepared = data.copy()
    prepared["text"] = prepared["statement"].map(normalize_statement)
    prepared["parameters"] = [problem_key(skill, statement)
        for skill, statement in zip(prepared["skill"], prepared["statement"])]
    
    return prepared


def check_overlap(synthetic_df, datasets):
    """
    Finds synthetic problems that also appear in the reference datasets.

    Matches normalized text across skills and problem keys within each skill.
    Returns a summary and a table of matching problem pairs.
    """
    match_columns = ["synthetic_index", "reference_id", "skill", "synthetic_statement", "reference_statement"]
    summary_columns = ["dataset", "text_overlap", "parameter_overlap", "overlapping_synthetic_rows", 
                       "unparsed_synthetic_rows", "unparsed_reference_rows"]
    detail_columns = ["dataset", *match_columns, "match_type"]

    synthetic = add_matching_columns(synthetic_df[["skill", "statement"]])
    synthetic["synthetic_index"] = range(len(synthetic))
    synthetic = synthetic.rename(columns={"statement": "synthetic_statement"})

    unparsed_synthetic = synthetic["parameters"].isna().sum()
    summary_rows = []
    dataset_matches = []

    for dataset_name, data in datasets.items():
        reference = add_matching_columns(data[["id", "skill", "statement"]])
        reference = reference.rename(columns={"id": "reference_id", "statement": "reference_statement"})

        matching_rules = {"text": ["text"], "parameters": ["skill", "parameters"]}
        matches_by_type, overlap_counts = [], {}

        for match_type, join_columns in matching_rules.items():
            reference_columns = ["reference_id", "reference_statement", *join_columns]

            valid_synthetic, valid_reference = synthetic.dropna(subset=join_columns), reference.dropna(subset=join_columns)
            matched = valid_synthetic.merge(valid_reference[reference_columns], on=join_columns, how="inner", sort=False)

            overlap_counts[match_type] = (matched["synthetic_index"].nunique())
            matches_by_type.append(matched[match_columns].assign(match_type=match_type))

        matches = (pd.concat(matches_by_type, ignore_index=True) .drop_duplicates())

        if not matches.empty:
            matches = (matches.groupby(match_columns, sort=False, dropna=False)["match_type"].agg("+".join).reset_index())

        matches.insert(0, "dataset", dataset_name)
        dataset_matches.append(matches.reindex(columns=detail_columns))

        relevant_reference = reference["skill"].isin(synthetic["skill"])
        unparsed_reference = (reference["parameters"].isna() & relevant_reference).sum()

        summary_rows.append({
            "dataset": dataset_name,
            "text_overlap": overlap_counts["text"],
            "parameter_overlap": overlap_counts["parameters"],
            "overlapping_synthetic_rows": (
                matches["synthetic_index"].nunique()
            ),
            "unparsed_synthetic_rows": unparsed_synthetic,
            "unparsed_reference_rows": unparsed_reference
        })

    summary = pd.DataFrame(summary_rows, columns=summary_columns)

    if dataset_matches:
        details = pd.concat(dataset_matches, ignore_index=True)
    else:
        details = pd.DataFrame(columns=detail_columns)

    return summary, details

def remove_synthetic_overlaps(synthetic_df, overlap_matches, exclude=("validation", "test")):
    """
    Removes matching row positions from selected reference datasets.
    """
    positions = overlap_matches.loc[overlap_matches["dataset"].isin(exclude), "synthetic_index"]
    keep = ~pd.RangeIndex(len(synthetic_df)).isin(positions)

    return synthetic_df.iloc[keep].reset_index(drop=True).copy()
