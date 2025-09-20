import numpy as np
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from load_data import load_healthrisk
from preprocess import preprocess

MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"

def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "precision_macro": precision_score(labels, preds, average="macro"),
        "recall_macro": recall_score(labels, preds, average="macro"),
    }

if __name__ == "__main__":
    df = load_healthrisk()
    df, le, label_map = preprocess(df)

    # Train/val split
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_fn(batch):
        return tokenizer(batch['text'], truncation=True, padding="max_length", max_length=256)

    ds_train = Dataset.from_pandas(train_df).map(tokenize_fn, batched=True)
    ds_val = Dataset.from_pandas(val_df).map(tokenize_fn, batched=True)

    cols = ["input_ids", "attention_mask", "label"]
    ds_train.set_format(type="torch", columns=cols)
    ds_val.set_format(type="torch", columns=cols)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(le.classes_))

    training_args = TrainingArguments(
        output_dir="models/clinicalbert_risk",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model("models/clinicalbert_risk")
    tokenizer.save_pretrained("models/clinicalbert_risk")
