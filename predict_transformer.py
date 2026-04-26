import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import sys
import os

def main():
    print("====================================")
    print("  TRANSFORMER FAKE NEWS PREDICTOR   ")
    print("====================================")
    
    model_dir = "saved_transformer_model"
    
    if not os.path.exists(model_dir):
        print(f"Error: Model directory '{model_dir}' not found!")
        print("Please run 'python train_transformer.py' first to train and save the model.")
        sys.exit(1)
        
    print("Loading fine-tuned Transformer model and tokenizer...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    
    print("Model loaded successfully!\n")
    print("Type 'quit' or 'exit' to stop.")
    print("-" * 36)
    
    while True:
        try:
            text = input("\nEnter a news statement to verify: ")
            
            if text.strip().lower() in ['quit', 'exit']:
                print("Exiting...")
                break
                
            if not text.strip():
                continue
                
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
