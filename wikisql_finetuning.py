from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from datasets import load_dataset
import numpy as np
import evaluate

# ✅ 1. Load dataset (use your own .csv or a Hugging Face dataset)
# The CSV should have two columns: "question" and "sql"
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from datasets import load_dataset

dataset = load_dataset("wikisql", trust_remote_code=True)
print(dataset)
print(dataset["train"][0])


train_dataset = dataset["train"].select(range(2000))       # first 2000 examples
eval_dataset = dataset["validation"].select(range(500))   # first 500 examples


# ✅ 2. Load model and tokenizer
model_name = "google/flan-t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# ✅ 3. Preprocessing function
def preprocess_function(examples):
    inputs = [f"translate to SQL: {q}" for q in examples["question"]]
    targets = [sql["human_readable"] for sql in examples["sql"]]

    model_inputs = tokenizer(
        inputs,
        max_length=128,
        truncation=True,
        padding="max_length",   # ✅ added
    )

    labels = tokenizer(
        targets,
        max_length=256,
        truncation=True,
        padding="max_length",   # ✅ added
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs



tokenized_train = train_dataset.map(preprocess_function, batched=True)
tokenized_eval = eval_dataset.map(preprocess_function, batched=True)

# ✅ 4. Metrics (optional)
metric = evaluate.load("bleu")

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    result = metric.compute(predictions=decoded_preds, references=[[l] for l in decoded_labels])
    return {"bleu": result["bleu"]}

# ✅ 5. Training configuration
training_args = Seq2SeqTrainingArguments(
    output_dir="./t5-sql-finetuned",
    eval_strategy="epoch",  # ✅ updated key (as Transformers 4.46+ renamed it)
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
    logging_steps=10,
    no_cuda=False,
    #padding=True,  # ✅ ensures padding consistency
)


# ✅ 6. Trainer
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# ✅ 7. Start fine-tuning
trainer.train()

# ✅ 8. Save final model
trainer.save_model("./t5-sql-finetuned-final")
tokenizer.save_pretrained("./t5-sql-finetuned-final")

print("✅ Fine-tuning complete! Model saved in ./t5-sql-finetuned-final")
