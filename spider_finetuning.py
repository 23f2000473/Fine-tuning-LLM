from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from datasets import Dataset, DatasetDict
import json
import evaluate
import os

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# ==============================
# 1️⃣ Load and simplify Spider JSON
# ==============================

def load_spider_json(path):
    """Extract question & SQL pairs from Spider JSON."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Each record has many fields, but we only need 'question' and 'query'
    simplified = [{"question": item["question"], "query": item["query"]}
                  for item in data if "question" in item and "query" in item]
    return simplified


train_data = load_spider_json(r"P:\New folder\spider_data\spider_data\train_spider.json")
val_data = load_spider_json(r"P:\New folder\spider_data\spider_data\dev.json")

# ✅ Convert to Hugging Face DatasetDict
dataset = DatasetDict({
    "train": Dataset.from_list(train_data),
    "validation": Dataset.from_list(val_data)
})

print(dataset)
print(dataset["train"][0])

# (Optional) Use subset for quick testing
train_dataset = dataset["train"].select(range(7000))
eval_dataset = dataset["validation"].select(range(500))

# ==============================
# 2️⃣ Load model & tokenizer
# ==============================
model_name = "google/flan-t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# ==============================
# 3️⃣ Preprocess function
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


tokenized_train = train_dataset.map(preprocess_function, batched=True)
tokenized_eval = eval_dataset.map(preprocess_function, batched=True)

# ==============================
# 4️⃣ Metrics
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
# 5️⃣ Training Configuration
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
    fp16=False,
    logging_dir="./logs",
    logging_strategy="steps",
    logging_steps=50,
)

# ==============================
# 6️⃣ Trainer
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
# 7️⃣ Train & Save
# ==============================
trainer.train()

trainer.save_model("./t5-sql-finetuned-final")
tokenizer.save_pretrained("./t5-sql-finetuned-final")

print("✅ Fine-tuning complete! Model saved in ./t5-sql-finetuned-final")
