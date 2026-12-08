"""
Translation script for Medical Leaflets (Ukrainian -> English).
Translates BOTH raw text and JSON (keys + values).
Uses Qwen2.5-32B-Instruct with vLLM tensor parallelism.
"""

import os
import json
import random
import time
from enum import Enum
from typing import Union, List

import torch
from pydantic import BaseModel, Field, ConfigDict
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams

# ─────────────────────────────────────────────
# 1. Configuration
# ─────────────────────────────────────────────
model_id         = "./Qwen2.5-32B-Instruct" 
input_file_path  = "updated_test_set_v2.jsonl"
output_file_path = "translated_test_set_v3_english.jsonl"

# --- SMOKE TEST CONFIGURATION ---
SMOKE_TEST = False
MAX_EXAMPLES = 2        # Keep small for testing!
SEED = 42

TP_SIZE       = 2       # 32B requires 2x A100 GPUs (assuming bf16)
MAX_MODEL_LEN = 32768   # Plenty of room for medical texts
MAX_TOKENS    = 8192    # Elevated for generating full translated texts

# ─────────────────────────────────────────────
# Preprocessing Functions (Added for Translation)
# ─────────────────────────────────────────────
HEAD, TAIL = 4500, 5000
MARK = "\n[... fragment omitted ...]\n" # Translated to English so the model understands it

def cut_russian(t):
    idx = t.upper().find("ИНСТРУКЦИЯ", 2000)
    return t[:idx] if idx != -1 else t

def cap(t):
    if len(t) > HEAD + TAIL + len(MARK):
        return t[:HEAD] + MARK + t[-TAIL:]
    return t

# ─────────────────────────────────────────────
# 2. Pydantic Schema (Fully English)
# ─────────────────────────────────────────────
# By removing the Ukrainian aliases, Pydantic will naturally use 
# these exact variable names as the JSON keys.

class Manufacturer(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(description="Name of the manufacturer")
    country: str = Field(description="Country of the manufacturer")

class ExpiryUnit(str, Enum):
    year = "year"
    month = "month"
    day = "day"
    years = "years"
    months = "months"
    days = "days"

class Expiry(BaseModel):
    model_config = ConfigDict(extra="ignore")
    value: Union[int, float] = Field(description="Numeric value of shelf life")
    unit: ExpiryUnit = Field(description="Unit of measurement (year, month, day)")

class Dosage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    value: Union[int, float] = Field(description="Numeric value of dosage")
    unit:  str               = Field(description="Unit of measurement for dosage (e.g., mg, ml)")

class Packaging(BaseModel):
    model_config = ConfigDict(extra="ignore")
    units_count:         List[Union[int, float]] = Field(description="Number of units (e.g., tablets) in the primary container")
    unit:                str                     = Field(description="The unit item (e.g., tablet, capsule)")
    primary_container:   List[str]               = Field(description="Primary container type (e.g., blister, bottle)")
    primary_count:       List[Union[int, float]] = Field(description="Number of primary containers")
    secondary_container: str                     = Field(description="Secondary container type (e.g., carton box)")
    extras:              List[str]               = Field(description="Additional items in the package. Return [] if none.")

class TabletForm(BaseModel):
    model_config = ConfigDict(extra="ignore")
    form:      str             = Field(description="Dosage form (e.g., tablets, capsules)")
    dosage:    List[Dosage]    = Field(description="Available dosages")
    packaging: List[Packaging] = Field(description="Available packaging configurations")

class Leaflet(BaseModel):
    model_config = ConfigDict(extra="ignore")
    trade_name:     str                     = Field(description="Trade name of the medicine")
    dosage_form:    Union[TabletForm, str]  = Field(description="Form of the medicine and packaging details")
    by_rx:          bool                    = Field(description="Is it available by prescription only? (true/false)")
    composition:    str                     = Field(description="Active ingredients and composition")
    pharma_group:   str                     = Field(description="Pharmacotherapeutic group")
    manufacturer_1: Manufacturer            = Field(description="Primary manufacturer details")
    expiry:         Expiry                  = Field(description="Shelf life details")

json_schema_dict = Leaflet.model_json_schema()

# ─────────────────────────────────────────────
# 3. Main Execution
# ─────────────────────────────────────────────
def main():
    if not os.path.exists(input_file_path):
        print(f"Error: Input file '{input_file_path}' not found.")
        return

    with open(input_file_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    if SMOKE_TEST:
        print(f"⚠️ RUNNING IN SMOKE TEST MODE ({MAX_EXAMPLES} examples) ⚠️", flush=True)
        random.seed(SEED)
        rows = random.sample(rows, min(MAX_EXAMPLES, len(rows)))

    print(f"Loaded {len(rows)} records for translation.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    MAX_PROMPT_TOKENS = MAX_MODEL_LEN - MAX_TOKENS - 200 

    for ex in rows:
        # Convert text to tokens to check the true length
        tokens = tokenizer.encode(ex["input_text"])
        if len(tokens) > MAX_PROMPT_TOKENS:
            print(f"⚠️ Warning: Truncating record from {len(tokens)} down to {MAX_PROMPT_TOKENS} tokens.", flush=True)
            # Decode back to string, keeping only what fits in the context window
            ex["input_text"] = tokenizer.decode(tokens[:MAX_PROMPT_TOKENS])

    # --- BUILD PROMPTS ---
    text_prompts = []
    json_prompts = []

    for ex in rows:
        clean_text = cap(cut_russian(ex["input_text"]))
        # Prompt 1: Translate the raw input text
        text_msg = [
            {"role": "system", "content": "You are an expert medical translator. Translate the following Ukrainian medical leaflet into English. Maintain a highly professional and accurate medical tone. Output ONLY the English translation. Do not include markdown blocks or introductory text."},
            {"role": "user", "content": clean_text} # <--- Using clean_text here
        ]
        text_prompts.append(tokenizer.apply_chat_template(text_msg, tokenize=False, add_generation_prompt=True))

        # Prompt 2: Translate the ground-truth JSON (Keys and Values)
        json_msg = [
            {"role": "system", "content": "You are an expert medical data translator. I will provide a JSON object with Ukrainian keys and values. Translate BOTH the keys and the values into English. Map the data precisely to the English JSON schema you are constrained to. Ensure medical terms are translated accurately."},
            {"role": "user", "content": f"Translate this JSON to English:\n\n{ex['output_json']}"}
        ]
        json_prompts.append(tokenizer.apply_chat_template(json_msg, tokenize=False, add_generation_prompt=True))

    print(f"Initializing vLLM Engine ({model_id})...", flush=True)
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        tensor_parallel_size=TP_SIZE,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )

    # 1. TRANSLATE RAW TEXT (Unconstrained)
    print("\n--- PHASE 1: Translating Input Texts ---", flush=True)
    text_sampling = SamplingParams(
        temperature=0.3, # Low temp for accurate translation
        max_tokens=MAX_TOKENS,
        seed=SEED
    )
    text_outputs = llm.generate(text_prompts, text_sampling)

    # 2. TRANSLATE JSON (Constrained to the English Schema)
    print("\n--- PHASE 2: Translating Ground-Truth JSONs ---", flush=True)
    json_sampling = SamplingParams(
        temperature=0.1, 
        max_tokens=MAX_TOKENS,
        seed=SEED,
        guided_decoding=GuidedDecodingParams(json=json_schema_dict)
    )
    json_outputs = llm.generate(json_prompts, json_sampling)

    # --- COMBINE AND SAVE ---
    print(f"\nSaving translated dataset to {output_file_path}...", flush=True)
    with open(output_file_path, "w", encoding="utf-8", errors="replace") as outfile:
        for idx, ex in enumerate(rows):
            translated_text = text_outputs[idx].outputs[0].text.strip()
            translated_json_str = json_outputs[idx].outputs[0].text.strip()
            
            # Parse the new JSON to extract the trade name safely
            try:
                parsed_json = json.loads(translated_json_str)
                # We now pull from the English "trade_name" key
                trade_name_helper_en = parsed_json.get("trade_name", ex.get("trade_name_helper", ""))
            except json.JSONDecodeError:
                parsed_json = translated_json_str
                trade_name_helper_en = ex.get("trade_name_helper", "")

            new_row = {
                "input_text": translated_text,
                "output_json": json.dumps(parsed_json, ensure_ascii=False) if isinstance(parsed_json, dict) else translated_json_str,
                "trade_name_helper": trade_name_helper_en
            }
            
            outfile.write(json.dumps(new_row, ensure_ascii=False) + "\n")
            
            # Print a preview to the terminal during the smoke test
            if SMOKE_TEST:
                print(f"\n--- Result {idx+1} Preview ---")
                print(f"Trade Name: {trade_name_helper_en}")
                print(f"JSON Output:\n{json.dumps(parsed_json, indent=2, ensure_ascii=False) if isinstance(parsed_json, dict) else parsed_json}")
                print("-" * 30)

    print(f"\n✅ Translation complete. Saved {len(rows)} records.")

if __name__ == "__main__":
    main()
