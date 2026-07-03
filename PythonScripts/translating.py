!pip install -q transformers sentencepiece sacremoses accelerate

import os
import pandas as pd
import torch
from google.colab import drive
from transformers import MarianMTModel, MarianTokenizer
from tqdm.auto import tqdm

drive.mount('/content/drive')

SENTENCES_PATH = "/content/drive/MyDrive/sentences.tsv"
LABELS_PATH = "/content/drive/MyDrive/labels.tsv"

OUTPUT_SENTENCES_RO = "/content/drive/MyDrive/train_sentences_ro_stratified_10000.tsv"
OUTPUT_LABELS = "/content/drive/MyDrive/train_labels_ro_stratified_10000.tsv"

N_TOTAL = 10000
MIN_PER_LABEL = 150
RANDOM_STATE = 42

sentences = pd.read_csv(SENTENCES_PATH, sep="\t")
labels = pd.read_csv(LABELS_PATH, sep="\t")

label_cols = labels.columns[2:].tolist()

merged = sentences.merge(labels, on=["Text-ID", "Sentence-ID"])
merged[label_cols] = (merged[label_cols] > 0).astype(int)

print("Merged shape:", merged.shape)
print("Labels:", len(label_cols))

selected_indices = set()

for label in label_cols:
    positive_indices = merged.index[merged[label] == 1].tolist()

    if len(positive_indices) == 0:
        print("No examples for:", label)
        continue

    n_take = min(MIN_PER_LABEL, len(positive_indices))

    sampled = (
        merged.loc[positive_indices]
        .sample(n=n_take, random_state=RANDOM_STATE)
        .index
        .tolist()
    )

    selected_indices.update(sampled)

print("Selected after label coverage:", len(selected_indices))

remaining_needed = N_TOTAL - len(selected_indices)

if remaining_needed > 0:
    remaining_pool = merged.drop(index=list(selected_indices))

    random_extra = remaining_pool.sample(
        n=min(remaining_needed, len(remaining_pool)),
        random_state=RANDOM_STATE
    ).index.tolist()

    selected_indices.update(random_extra)

subset = merged.loc[list(selected_indices)].sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

print("Final subset shape:", subset.shape)

coverage = subset[label_cols].sum().sort_values()
print("\nLowest label counts in subset:")
print(coverage.head(15))

print("\nHighest label counts in subset:")
print(coverage.tail(10))

sentences_subset = subset[["Text-ID", "Sentence-ID", "Text"]].copy()
labels_subset = subset[["Text-ID", "Sentence-ID"] + label_cols].copy()


MODEL_NAME = "Helsinki-NLP/opus-mt-en-ro"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Translation device:", device)

tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
model = MarianMTModel.from_pretrained(MODEL_NAME).to(device)

def translate_batch(texts, batch_size=32, max_length=256):
    translated_texts = []

    for i in tqdm(range(0, len(texts), batch_size)):
        batch = texts[i:i + batch_size]

        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        ).to(device)

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_length=max_length,
                num_beams=4
            )

        outputs = tokenizer.batch_decode(generated, skip_special_tokens=True)
        translated_texts.extend(outputs)

    return translated_texts

texts = sentences_subset["Text"].astype(str).tolist()

sentences_subset["Text"] = translate_batch(
    texts,
    batch_size=32,
    max_length=256
)

sentences_subset.to_csv(OUTPUT_SENTENCES_RO, sep="\t", index=False)
labels_subset.to_csv(OUTPUT_LABELS, sep="\t", index=False)

print("\nSaved Romanian sentences to:", OUTPUT_SENTENCES_RO)
print("Saved matching labels to:", OUTPUT_LABELS)

print("\nPreview:")
print(sentences_subset.head())