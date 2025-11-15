from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from datasets import Dataset, DatasetDict, load_dataset, concatenate_datasets
import json
import evaluate
import os

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# ==============================
# 1️⃣ Load Spider JSON
# ==============================
def load_spider_json(path):
    """Extract question & SQL pairs from Spider JSON."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    simplified = [{"question": item["question"], "query": item["query"]}
                  for item in data if "question" in item and "query" in item]
    return simplified

spider_train = load_spider_json(r"P:\New folder\spider_data\spider_data\train_spider.json")
spider_val = load_spider_json(r"P:\New folder\spider_data\spider_data\dev.json")

spider_train_ds = Dataset.from_list(spider_train)
spider_val_ds = Dataset.from_list(spider_val)

print(f"✅ Loaded Spider: {len(spider_train_ds)} train, {len(spider_val_ds)} val")

# ==============================
# 2️⃣ Load WikiSQL dataset (limit to 30K)
# ==============================
wikisql = load_dataset("wikisql", trust_remote_code=True)

# Simplify WikiSQL format
wikisql_train = [{"question": ex["question"], "query": ex["sql"]["human_readable"]}
                 for ex in wikisql["train"]]
wikisql_val = [{"question": ex["question"], "query": ex["sql"]["human_readable"]}
               for ex in wikisql["validation"]]

wikisql_train_ds = Dataset.from_list(wikisql_train[:30000])   # ✅ limit to 30K
wikisql_val_ds = Dataset.from_list(wikisql_val)

print(f"✅ Loaded WikiSQL: {len(wikisql_train_ds)} train (30K limited), {len(wikisql_val_ds)} val")

# ==============================
# 3️⃣ Combine both datasets
# ==============================
combined_train = concatenate_datasets([wikisql_train_ds, spider_train_ds])
combined_val = concatenate_datasets([wikisql_val_ds, spider_val_ds])

dataset = DatasetDict({
    "train": combined_train,
    "validation": combined_val
})

print(f"✅ Combined dataset: {len(dataset['train'])} train, {len(dataset['validation'])} val")
print(dataset["train"][0])

# ==============================
# 4️⃣ Load model & tokenizer
# ==============================
model_name = "google/flan-t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# ==============================
# 5️⃣ Preprocess function
# ==============================
def preprocess_function(examples):
    inputs = [f"translate to SQL: {q}" for q in examples["question"]]
    targets = examples["query"]

    model_inputs = tokenizer(
        inputs,
        max_length=128,
        truncation=True,
        padding="max_length"
    )

    labels = tokenizer(
        targets,
        max_length=256,
        truncation=True,
        padding="max_length"
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


tokenized_train = dataset["train"].map(preprocess_function, batched=True)
tokenized_eval = dataset["validation"].map(preprocess_function, batched=True)

# ==============================
# 6️⃣ Metrics
# ==============================
metric = evaluate.load("bleu")

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    result = metric.compute(predictions=decoded_preds,
                            references=[[l] for l in decoded_labels])
    return {"bleu": result["bleu"]}

# ==============================
# 7️⃣ Training Configuration
# ==============================
training_args = Seq2SeqTrainingArguments(
    output_dir="./t5-sql-finetuned",
    evaluation_strategy="epoch",
    learning_rate=5e-5,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    weight_decay=0.01,
    save_total_limit=2,
    num_train_epochs=1,
    predict_with_generate=True,
    fp16=False,  # Set True if you have a good GPU
    logging_dir="./logs",
    logging_strategy="steps",
    logging_steps=200,
)

# ==============================
# 8️⃣ Trainer
# ==============================
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# ==============================
# 9️⃣ Train & Save
# ==============================
trainer.train()

trainer.save_model("./new-sql-finetuned-final")
tokenizer.save_pretrained("./new-sql-finetuned-final")

print("✅ Fine-tuning complete! Combined (WikiSQL 30K + Spider full) model saved in ./t5-sql-finetuned-final")
