import os, json, random, numpy as np, pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, TrainingArguments, Trainer)

os.makedirs("models/sentiment_model", exist_ok=True)
SEED = 42
random.seed(SEED); np.random.seed(SEED)

data_path = "data/cleaned_feedbacks.csv"
df = pd.read_csv(data_path)
df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

label2id = {"Negative":0, "Neutral":1, "Positive":2}
id2label = {v:k for k,v in label2id.items()}
df["label"] = df["sentiment"].map(label2id)

train_df, test_df = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["label"])

model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize(batch):
    return tokenizer(batch["cleaned_feedback"], truncation=True)

train_ds = Dataset.from_pandas(train_df[["cleaned_feedback","label"]])
test_ds  = Dataset.from_pandas(test_df[["cleaned_feedback","label"]])

train_ds = train_ds.map(tokenize, batched=True)
test_ds  = test_ds.map(tokenize, batched=True)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=3, id2label=id2label, label2id=label2id
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}

args = TrainingArguments(
    output_dir="models/sentiment_model",
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    num_train_epochs=2,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_steps=50,
    seed=SEED,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

trainer.train()

print("\n📊 Evaluation on hold-out set:")
metrics = trainer.evaluate()
for k,v in metrics.items():
    if isinstance(v, float):
        print(f"{k}: {v:.4f}")
    else:
        print(f"{k}: {v}")

# Save model + tokenizer
save_dir = "models/sentiment_model"
trainer.save_model(save_dir)  # saves model + config
tokenizer.save_pretrained(save_dir)

with open(os.path.join(save_dir, "label_map.json"), "w") as f:
    json.dump({"label2id": label2id, "id2label": id2label}, f)

with open("models/sentiment_model.pkl", "w") as f:
    f.write("Use models/sentiment_model/ with Transformers for inference.\n")

print(f"\n💾 Saved model to {save_dir} and models/sentiment_model.pkl (pointer file).")
