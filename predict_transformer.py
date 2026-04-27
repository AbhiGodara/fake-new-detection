import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import sys
import os

def main():
    print("====================================")
    print("  TRANSFORMER FAKE NEWS PREDICTOR   ")
    print("====================================")
    
    model_dir = r"D:\ml_udemy\00 ML CODE\Projects\fake news detection\transformer_model\content\saved_transformer_model"
    
    if not os.path.exists(model_dir):
        print(f"Error: Model directory '{model_dir}' not found!")
        print("Please run 'python train_transformer.py' first to train and save the model.")
        sys.exit(1)
        
    print("Loading fine-tuned Transformer model and tokenizer...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    
    print("Model loaded successfully!\n")
    print("Type 'quit' or 'exit' in any prompt to stop.")
    print("-" * 36)
    
    while True:
        try:
            print("\n--- New Verification ---")
            
            raw_input = input("Paste an entire TSV row from the dataset (or type 'quit'): ").strip()
            if raw_input.lower() in ['quit', 'exit']: break
            if not raw_input: continue
                
            parts = raw_input.split('\t')
            
            # If the user pasted a TSV row, it will have at least 11 columns
            if len(parts) >= 11:
                statement = parts[0].strip()
                speaker = parts[2].strip()
                party = parts[5].strip()
                
                try:
                    past_lies = int(float(parts[6])) + int(float(parts[7])) + int(float(parts[10]))
                    past_truths = int(float(parts[8])) + int(float(parts[9]))
                except:
                    past_lies = 0
                    past_truths = 0
            else:
                # If they just type a normal sentence without tabs, fallback to unknown
                statement = raw_input
                speaker = "unknown"
                party = "unknown party"
                past_lies = 0
                past_truths = 0
                
            # We MUST pass the text to the model exactly how it saw it during training!
            text = f"Speaker: {speaker} | Party: {party} | Past Lies: {past_lies} | Past Truths: {past_truths} | Statement: {statement}"
            
            print(f"\nAnalyzing string: {text}")
            
            # Tokenize input
            inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Predict
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                prediction = torch.argmax(logits, dim=1).item()
                probabilities = torch.nn.functional.softmax(logits, dim=1)[0]
            
            fake_prob = probabilities[1].item() * 100
            true_prob = probabilities[0].item() * 100
            
            # In our label mapping: 1 = Fake News, 0 = True News
            if prediction == 1:
                print(f">> PREDICTION: 🚨 FAKE NEWS 🚨 (Confidence: {fake_prob:.2f}%)")
            else:
                print(f">> PREDICTION: ✅ TRUE NEWS ✅ (Confidence: {true_prob:.2f}%)")
                
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
