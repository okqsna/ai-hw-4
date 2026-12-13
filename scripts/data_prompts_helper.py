import pandas as pd
from sklearn.model_selection import train_test_split
from scripts.evaluation_helper import evaluate_predictions

def teacher_prompt(statement):
    """
    Prompt formation helper for Qwen-3-4b.
    """
    return ("Розв'яжи задачу українською. "
        "Стисло поясни розв'язання та покажи потрібні обчислення.\n"
        "Заверши окремим рядком: Відповідь: <число>\n"
        "У фінальній відповіді не додавай одиниць вимірювання. "
        "Десяткові числа записуй з крапкою без зайвих кінцевих нулів, "
        "звичайні дроби — у скороченому вигляді a/b.\n\n"
        f"Задача: {statement}")

def split_data(data, val_size=0.2, seed=42):
    """
    Splits the data into training and validation sets while preserving skill proportions.
    """
    train_data, val_data = train_test_split(data, test_size=val_size, 
                                            stratify=data["skill"], random_state=seed)
    return train_data, val_data

def build_preference_pairs(candidates):
    """
    Builds one correct/incorrect solution pair per problem and reports candidate coverage for DPO.
    """
    results = evaluate_predictions(candidates)
    pairs, coverage = [], []

    for problem_id, group in results.groupby("_problem_id", sort=False):
        correct = group.loc[group["correct_prediction"]]
        incorrect = group.loc[group["predicted_answer"].notna() & ~group["correct_prediction"]]

        row = group.iloc[0]
        coverage.append({"_problem_id": problem_id, 
                         "skill": row["skill"], 
                         "n_correct": len(correct), 
                         "n_incorrect": len(incorrect)})

        if correct.empty or incorrect.empty:
            continue

        pairs.append({"_problem_id": problem_id, "skill": row["skill"], "statement": row["statement"],
                      "prompt": [{"role": "user", "content": teacher_prompt(row["statement"])}],
                      "chosen": [{"role": "assistant", "content": correct.iloc[0]["raw_output"]}],
                      "rejected": [{"role": "assistant", "content": incorrect.iloc[0]["raw_output"]}]})

    return pd.DataFrame(pairs, columns=["_problem_id", "skill", "statement", 
                                        "prompt", "chosen", "rejected"]), pd.DataFrame(coverage)

def pair_fits(example, tokenizer, MAX_LENGTH=1024):
    """
    Checks whether both preference sequences fit within the token limit.
    """
    return all(len(tokenizer.apply_chat_template(example["prompt"] + example[key], 
                                                 tokenize=True)) + 8 <= MAX_LENGTH for key in ("chosen", "rejected"))


def zero_shot(statement):
    """
    Prompt formation helper for zero-shot prompting strategy.
    """
    return (
        "Розв'яжи задачу. Виведи лише: Відповідь: <число>.\n"
        "Без пояснень та одиниць вимірювання. "
        "Десяткові числа записуй з крапкою, без зайвих кінцевих нулів; "
        "звичайні дроби - у скороченому вигляді a/b.\n\n"
        f"{statement}")

def few_shot_chain_of_thoughts(statement, examples):
    """
    Prompt formation helper for few-shot chain-of-thoughts prompting strategy.
    """
    examples = "\n\n".join(f"Задача: {row.statement}\n" 
                                 f"Розв’язання: {row.solution.strip()}\n"
                                 f"Відповідь: {row.answer}"
                                 for row in examples.itertuples(index=False))

    return (
        "Розв'яжи задачу покроково, як у прикладах. "
        "Пояснення має бути коротким.\n"
        "Заверши окремим рядком: Відповідь: <число>.\n"
        "У фінальній відповіді не додавай одиниць вимірювання. "
        "Десяткові числа записуй з крапкою без зайвих кінцевих нулів, "
        "звичайні дроби - у скороченому вигляді a/b.\n\n"
        f"Приклади:\n\n{examples}\n\n"
        f"Нова задача: {statement}\n"
        "Розв’язання:"
    )

def plan_then_solve(statement):
    """
    Prompt formation helper for plan-then-solve prompting strategy.
    """
    return (
        "Розв’яжи математичну задачу у 2 етапи.\n"
        "1. План: коротко визнач, що потрібно знайти та які дії виконати.\n"
        "2. Розв'язання: виконай заплановані дії та покажи обчислення.\n"
        "Заверши окремим рядком: Відповідь: <число>.\n"
        "У фінальній відповіді не додавай одиниць вимірювання. "
        "Десяткові числа записуй з крапкою без зайвих кінцевих нулів, "
        "звичайні дроби - у скороченому вигляді a/b.\n\n"
        f"Задача: {statement}")


def prompt_chat_formation(tokenizer, prompt, response=None, **template_kwargs):
    """
    Formats a prompt and optional response using the tokenizer's chat template.
    """
    messages = [{"role": "user", "content": prompt}]

    if response is not None:
        messages.append({"role": "assistant", "content": response})

    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=response is None, **template_kwargs)