import joblib
import sys
import os

def main():
    print("====================================")
    print("       FAKE NEWS PREDICTOR          ")
    print("====================================")
    
    if not os.path.exists('models/tfidf_vectorizer.pkl') or not os.path.exists('models/svm_model.pkl'):
        print("Error: Required model files not found!")
        print("Please run all cells in 'fake_news_models.ipynb' first to train and save the models.")
        sys.exit(1)
        
    print("Loading TF-IDF vectorizer and SVM model...")
    # Load the vectorizer
    vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
    # Load the SVM model (as it was the best performing in the paper)
    model = joblib.load('models/svm_model.pkl')
    
    print("Models loaded successfully!\n")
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
                
            # Preprocess text and predict
            text_vectorized = vectorizer.transform([text])
            prediction = model.predict(text_vectorized)[0]
            
            # In our label mapping: 1 = Fake News, 0 = True News
            if prediction == 1:
                print(">> PREDICTION: 🚨 FAKE NEWS 🚨")
            else:
                print(">> PREDICTION: ✅ TRUE NEWS ✅")
                
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
