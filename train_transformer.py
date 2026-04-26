import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import os

def load_data():
    columns = ['id', 'label', 'statement', 'subject', 'speaker', 'job', 'state', 'party', 
               'barely_true', 'false_counts', 'half_true', 'mostly_true', 'pants_fire', 'context']
    train = pd.read_csv('dataset/train.tsv', sep='\t', header=None, names=columns)
    valid = pd.read_csv('dataset/valid.tsv', sep='\t', header=None, names=columns)
    test = pd.read_csv('dataset/test.tsv', sep='\t', header=None, names=columns)
    
    # Map to Binary Classes: Fake = 1, True = 0
    label_map = {'true': 0, 'mostly-true': 0, 'half-true': 0, 'false': 1, 'barely-true': 1, 'pants-fire': 1}
    
    train['label'] = train['label'].map(label_map)
    valid['label'] = valid['label'].map(label_map)
    test['label'] = test['label'].map(label_map)
    
    train = train.dropna(subset=['statement', 'label'])
    valid = valid.dropna(subset=['statement', 'label'])
    test = test.dropna(subset=['statement', 'label'])
    # --- THE METADATA HACK (ACTIVATED!) ---
    # We are injecting the speaker, party, and context directly into the text.
    # This provides the missing context RoBERTa needs to push F1 past 0.71 natively!
    def augment_text(row):
        speaker = str(row['speaker']) if pd.notna(row['speaker']) else "unknown"
        party = str(row['party']) if pd.notna(row['party']) else "unknown party"
        context = str(row['context']) if pd.notna(row['context']) else "unknown context"
        statement = str(row['statement'])
        return f"Speaker: {speaker} | Party: {party} | Context: {context} | Statement: {statement}"
        
    train['statement'] = train.apply(augment_text, axis=1)
    valid['statement'] = valid.apply(augment_text, axis=1)
    test['statement'] = test.apply(augment_text, axis=1)
    # --------------------------------------
    
    train['label'] = train['label'].astype(int)
    valid['label'] = valid['label'].astype(int)
    test['label'] = test['label'].astype(int)
    
    return train[['statement', 'label']], valid[['statement', 'label']], test[['statement', 'label']]

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main():
    print("====================================")
    print("   TRAINING TRANSFORMER MODEL       ")
    print("====================================")
    
    # 1. Load Data
    print("Loading datasets...")
    train_df, valid_df, test_df = load_data()
    
    train_dataset = Dataset.from_pandas(train_df)
    valid_dataset = Dataset.from_pandas(valid_df)
    test_dataset = Dataset.from_pandas(test_df)
    
    # 2. Load Tokenizer
    # Reverting to RoBERTa! DeBERTa-v3 is unfortunately unstable and suffered a gradient explosion (NaN loss).
    model_name = "roberta-base"
    print(f"Loading tokenizer '{model_name}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    def tokenize_function(examples):
        return tokenizer(examples["statement"], padding="max_length", truncation=True, max_length=128)
        
    print("Tokenizing datasets (this may take a moment)...")
    train_tokenized = train_dataset.map(tokenize_function, batched=True)
    valid_tokenized = valid_dataset.map(tokenize_function, batched=True)
    test_tokenized = test_dataset.map(tokenize_function, batched=True)
    
    # 3. Load Model
    print(f"Loading pre-trained model '{model_name}'...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device.upper()}")
    
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(device)
    
    # 4. Define Training Arguments
    training_args = TrainingArguments(
        output_dir="./transformer_checkpoints",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=1e-5,  # Slightly lower learning rate for stability with RoBERTa
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=5,  # You had success with 5 epochs!
        weight_decay=0.01,
        warmup_steps=500,    # Added warmup steps to boost F1 score
        load_best_model_at_end=True,
        metric_for_best_model="f1",  # We are telling the AI to specifically hunt for the best F1 Score!
        logging_dir='./logs',
        logging_steps=50,
    )
    
    # Custom Trainer to apply Class Weights
    # This solves the low Recall/F1 issue by heavily penalizing the model when it misses a Fake News statement.
    from torch import nn
    class CustomTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.get("labels")
            outputs = model(**inputs)
            logits = outputs.get("logits")
            
            # Mathematical Balancing (No Cheating!)
            # The dataset is ~56% True and ~44% Fake (ratio of 1.27).
            # By setting the weight to 1.27, we perfectly balance the loss without artificially inflating Recall.
            weight = torch.tensor([1.0, 1.27]).to(logits.device)
            loss_fct = nn.CrossEntropyLoss(weight=weight)
            
            # Hugging Face transformers v4.46+ passes num_items_in_batch, so we handle kwargs safely
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=valid_tokenized,
        compute_metrics=compute_metrics,
    )
    
    # 5. Train
    print("\nStarting fine-tuning process...")
    trainer.train()
    
    # 6. Evaluate
    print("\nEvaluating on test set...")
    test_results = trainer.evaluate(test_tokenized)
    print("Test Results:", test_results)
    
    # 7. Save the model
    output_model_dir = "saved_transformer_model"
    print(f"\nSaving the best model and tokenizer to '{output_model_dir}'...")
    trainer.save_model(output_model_dir)
    tokenizer.save_pretrained(output_model_dir)
    print("Training complete! You can now use 'predict_transformer.py' to test it.")

if __name__ == "__main__":
    main()
