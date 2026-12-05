from sklearn.model_selection import train_test_split

def split_data(data, val_size=0.2, seed=42):
    """
    Splits the data into training and validation sets.
    """
    train_data, val_data = train_test_split(data, test_size=val_size, 
                                            stratify=data["skill"], random_state=seed)
    return train_data, val_data


def zero_shot(statement):
    return (
        "Розв'яжи задачу. Виведи лише: Відповідь: <число>.\n"
        "Без пояснень та одиниць вимірювання. "
        "Десяткові числа записуй з крапкою, без зайвих кінцевих нулів; "
        "звичайні дроби - у скороченому вигляді a/b.\n\n"
        f"{statement}"
    )

def few_shot_chain_of_thoughts(statement, examples):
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
    return (
        "Розв’яжи математичну задачу у 2 етапи.\n"
        "1. План: коротко визнач, що потрібно знайти та які дії виконати.\n"
        "2. Розв'язання: виконай заплановані дії та покажи обчислення.\n"
        "Заверши окремим рядком: Відповідь: <число>.\n"
        "У фінальній відповіді не додавай одиниць вимірювання. "
        "Десяткові числа записуй з крапкою без зайвих кінцевих нулів, "
        "звичайні дроби - у скороченому вигляді a/b.\n\n"
        f"Задача: {statement}")


def prompt_chat_formation(tokenizer, prompt, response=None):
    messages = [{"role": "user", "content": prompt}]

    if response is not None:
        messages.append({"role": "assistant", "content": response})

    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=response is None)