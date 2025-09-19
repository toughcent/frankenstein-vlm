import json
import os
import random
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm

# ======================
# CONFIGURATION
# ======================

INPUT_DATASET_PATH = "chat.json"
OUTPUT_JSONL_PATH = "translated_dataset.jsonl"
BATCH_SIZE = 500
SAMPLE_SIZE = 404625
RANDOM_SEED = 42

TARGET_LANGS = ['cat_Latn', 'sin_Sinh', 'nld_Latn', 'tam_Taml', 'azb_Arab', 'zul_Latn', 'hin_Deva', 'kan_Knda', 'hau_Latn', 'tur_Latn', 'por_Latn', 'ibo_Latn', 'arb_Arab', 'kat_Geor', 'eus_Latn', 'kaz_Cyrl', 'tir_Ethi', 'hye_Armn', 'mar_Deva', 'mal_Mlym', 'mag_Deva', 'ind_Latn', 'mya_Mymr', 'bos_Latn', 'azj_Latn', 'ita_Latn', 'lug_Latn', 'ckb_Arab', 'deu_Latn', 'tgk_Cyrl', 'yor_Latn', 'prs_Arab', 'kmr_Latn', 'kor_Hang', 'glg_Latn', 'fra_Latn', 'ukr_Cyrl', 'kas_Arab', 'bho_Deva', 'pan_Guru', 'vie_Latn', 'ben_Beng', 'mai_Deva', 'tel_Telu', 'hat_Latn', 'spa_Latn', 'lao_Laoo', 'som_Latn', 'ayr_Latn', 'zho_Hans', 'khm_Khmr', 'xho_Latn', 'dzo_Tibt', 'pol_Latn', 'ceb_Latn', 'tha_Thai', 'wol_Latn', 'amh_Ethi', 'awa_Deva', 'jpn_Jpan', 'afr_Latn', 'urd_Arab', 'rus_Cyrl', 'asm_Beng']

MODEL_NAME = "facebook/nllb-200-distilled-600M"
SRC_LANG = "eng_Latn"

# ======================
# SETUP
# ======================

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device).eval()

if device == "cuda":
    model.half()

# ======================
# TRANSLATION FUNCTION
# ======================

def translate_batch(texts, languages):
    """
    Translate a batch of texts to target languages.
    Returns list of translated strings.
    """
    if not texts:
        return []

    # Tokenize all texts
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)

    # Get forced_bos_token_id for each language
    lang_ids = [tokenizer.convert_tokens_to_ids(lang) for lang in languages]

    # Generate translations
    with torch.no_grad():
        translated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=lang_ids[0] if len(set(lang_ids)) == 1 else None,
            # ↑ NLLB doesn't support per-example forced_bos in batch — workaround below
            max_length=512,
        )

    # Decode
    translations = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)
    return translations

# ======================
# MEMOIZATION SYSTEM
# ======================

memo = {}  # key: (text, lang) → translation

def translate_memo(text, lang):
    key = (text, lang)
    if key not in memo:
        # But since we pre-translate all unique pairs, this should rarely be called live
        raise RuntimeError(f"Translation not precomputed for: {key}")
    return memo[key]

def extract_query_text(text_with_image):
    """Strip <image> token and surrounding whitespace for memo key."""
    return text_with_image.replace("<image>", "").strip()

# ======================
# LOAD & SAMPLE DATA
# ======================

print("Loading dataset...")
with open(INPUT_DATASET_PATH, "r", encoding="utf-8") as f:
    full_data = json.load(f)

if len(full_data) < SAMPLE_SIZE:
    raise ValueError(f"Dataset too small. Need {SAMPLE_SIZE}, got {len(full_data)}.")

random.shuffle(full_data)
sampled_data = full_data[:SAMPLE_SIZE]
print(f"Sampled {len(sampled_data)} entries.")

# Resume support
if os.path.exists(OUTPUT_JSONL_PATH):
    with open(OUTPUT_JSONL_PATH, "r", encoding="utf-8") as f:
        done = sum(1 for _ in f)
    print(f"Resuming: {done} entries already translated.")
    sampled_data = sampled_data[done:]
else:
    print("Starting fresh.")

# ======================
# PRE-COMPUTE ALL UNIQUE QUERY TRANSLATIONS
# ======================

print("Scanning for unique human queries...")

unique_queries = {'Write a terse but informative summary of the picture.', 'Give a short and clear explanation of the subsequent image.', 'Describe the image concisely.', 'Relay a brief, clear account of the picture shown.', 'Summarize the visual content of the image.', 'Share a concise interpretation of the image provided.', 'Provide a brief description of the given image.', 'Create a compact narrative representing the image presented.', 'Offer a succinct explanation of the picture presented.', 'Render a clear and concise summary of the photo.', "Present a compact description of the photo's key features."}

query_tasks = []
query_tasks = [(query, lang) for query in unique_queries for lang in TARGET_LANGS]


# Deduplicate query_tasks
unique_query_tasks = list(set(query_tasks))
print(f"Found {len(unique_queries)} unique queries → {len(unique_query_tasks)} unique (query, lang) pairs.")

# Translate all unique query pairs in batches
BATCH_TRANSLATE_SIZE = 24

print(f"Pre-translating {len(unique_query_tasks)} unique (query, lang) pairs...")

for i in tqdm(range(0, len(unique_query_tasks), BATCH_TRANSLATE_SIZE), desc="Translating queries"):
    batch = unique_query_tasks[i:i+BATCH_TRANSLATE_SIZE]
    texts = [t[0] for t in batch]
    langs = [t[1] for t in batch]

    # Group by language (since forced_bos_token_id must be same per batch in NLLB)
    lang_groups = {}
    for text, lang in batch:
        lang_groups.setdefault(lang, []).append(text)

    for lang, group_texts in lang_groups.items():
        translations = translate_batch(group_texts, [lang] * len(group_texts))
        for text, trans in zip(group_texts, translations):
            memo[(text, lang)] = trans

print("All unique queries pre-translated and memoized.")

# ======================
# MAIN BATCH PROCESSING LOOP
# ======================

print("Starting main processing...")

for i in tqdm(range(0, len(sampled_data), BATCH_SIZE), desc="Batch"):
    batch = sampled_data[i:i+BATCH_SIZE]
    translated_batch = []

    for item in batch:
        tgt_lang = random.choice(TARGET_LANGS)
        new_item = json.loads(json.dumps(item))  # deep copy
        new_item["translated_to"] = tgt_lang
        success = True

        for turn in new_item["conversations"]:
            if turn["from"] == "human":
                original_text = turn["value"]
                clean_text = extract_query_text(original_text)

                try:
                    translated_clean = translate_memo(clean_text, tgt_lang)
                except Exception as e:
                    print(f"Memo lookup failed for ({clean_text}, {tgt_lang}): {e}")
                    success= False
                    break

                # Reinsert <image> if it was present
                if "<image>" in original_text:
                    # Simple reassembly: prepend/append based on original structure
                    if original_text.startswith("<image>"):
                        turn["value"] = "<image>\n" + translated_clean
                    else:
                        turn["value"] = translated_clean + "\n<image>"
                else:
                    turn["value"] = translated_clean

            elif turn["from"] == "gpt":
                # Translate GPT response live (no memo — assumed unique)
                try:
                    translated = translate_batch([turn["value"]], [tgt_lang])[0]
                    turn["value"] = translated
                except Exception as e:
                    print(f"translation failed: {e}")
                    success = False
                    break

        if success:
            translated_batch.append(new_item)

    # Save batch
    with open(OUTPUT_JSONL_PATH, "a", encoding="utf-8") as f:
        for entry in translated_batch:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"✅ Saved batch of {len(translated_batch)} entries. Total so far: {i + len(batch)}")
