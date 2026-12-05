import gc
import torch
from tqdm.auto import tqdm
from unsloth import FastModel
from transformers import AutoProcessor
from scripts.data_prompts_helper import prompt_chat_formation

def load_model(model_id):
    model, _ = FastModel.from_pretrained(model_name=model_id,
                                         max_seq_length=2048,
                                         load_in_4bit=True,
                                         full_finetuning=False)

    processor = AutoProcessor.from_pretrained(model_id, padding_side="left")

    return model.eval(), processor

def clear_memory():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

@torch.inference_mode()
def run_prompting(model_id, data, prompt_fn, batch_size=4, max_new_tokens=64):
    model, processor = load_model(model_id)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"

    prompts = [prompt_chat_formation(tokenizer, prompt_fn(statement)) for statement in data["statement"]]
    responses = []

    for start in tqdm(range(0, len(prompts), batch_size), desc=model_id):
        inputs = tokenizer(prompts[start:start + batch_size], padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, pad_token_id=tokenizer.pad_token_id)

        responses.extend(tokenizer.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True))

        del inputs, generated

    del model, processor
    clear_memory()

    return data.copy().assign(model=model_id, raw_output=responses)