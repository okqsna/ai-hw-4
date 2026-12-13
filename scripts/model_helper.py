import gc
import torch

from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig
from unsloth import FastModel
from scripts.data_prompts_helper import prompt_chat_formation


def load_model(model_id):
    """
    Loads a 4-bit model and its processor for inference.
    """
    model, _ = FastModel.from_pretrained(model_name=model_id,
                                         max_seq_length=2048,
                                         load_in_4bit=True,
                                         full_finetuning=False)

    processor = AutoProcessor.from_pretrained(model_id, padding_side="left")

    return model.eval(), processor

def clear_memory():
    """
    Collects unused objects and clears available GPU memory caches.
    """
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

@torch.inference_mode()
def run_prompting(model_id, data, prompt_fn, batch_size=4, max_new_tokens=64,
                  *, model=None, tokenizer=None, template_kwargs=None, generation_kwargs=None):
    """
    Generates responses in batches and returns a copy of the data with
    model and raw_output columns.
    """
    loaded_here = model is None

    if loaded_here:
        model, processor = load_model(model_id)
        tokenizer = processor.tokenizer

    if tokenizer is None:
        raise ValueError("Provide a tokenizer with the loaded model.")

    model.eval()
    tokenizer.padding_side = "left"

    prompts = [prompt_chat_formation(tokenizer, prompt_fn(statement), **(template_kwargs or {}))
               for statement in data["statement"]]

    generation_options = {"max_new_tokens": max_new_tokens, "do_sample": False,
                          "num_beams": 1, "pad_token_id": tokenizer.pad_token_id}
    generation_options.update(generation_kwargs or {})
    responses = []

    for start in tqdm(range(0, len(prompts), batch_size), desc=model_id):
        inputs = tokenizer(prompts[start:start + batch_size], padding=True,
                           add_special_tokens=False, return_tensors="pt").to(model.device)

        generated = model.generate(**inputs, **generation_options)
        responses.extend(tokenizer.batch_decode(generated[:, inputs["input_ids"].shape[1]:],
                                                 skip_special_tokens=True))

        del inputs, generated

    if loaded_here:
        del model, processor
        clear_memory()

    return data.copy().assign(model=model_id, raw_output=responses)


def load_teacher(model_id):
    """
    Loads a teacher model (Qwen-3-4b) in 4-bit NF4 precision on GPU 0 and its tokenizer.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")

    quantization_config = BitsAndBytesConfig(load_in_4bit=True,
                                              bnb_4bit_quant_type="nf4",
                                              bnb_4bit_compute_dtype=torch.float16,
                                              bnb_4bit_use_double_quant=True)

    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quantization_config, device_map={"": 0},
                                                 dtype=torch.float16)

    return model.eval(), tokenizer