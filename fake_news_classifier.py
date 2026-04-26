import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import argparse
import random
import time
import os

def load_and_preprocess_data():
    print("Loading data...")
    columns = ['id', 'label', 'statement', 'subject', 'speaker', 'job', 'state', 'party', 
               'barely_true', 'false_counts', 'half_true', 'mostly_true', 'pants_fire', 'context']
    try:
        train = pd.read_csv('dataset/train.tsv', sep='\t', header=None, names=columns)
        valid = pd.read_csv('dataset/valid.tsv', sep='\t', header=None, names=columns)
        test = pd.read_csv('dataset/test.tsv', sep='\t', header=None, names=columns)
        df = pd.concat([train, valid, test], ignore_index=True)
    except FileNotFoundError:
        print("Dataset not found. Please ensure 'dataset/train.tsv' exists.")
        return None, None
        
    # Map labels as per the paper: Fake = 1, True = 0
    label_map = {
        'true': 0, 'mostly-true': 0, 'half-true': 0,
        'false': 1, 'barely-true': 1, 'pants-fire': 1
    }
    df['binary_label'] = df['label'].map(label_map)
    df = df.dropna(subset=['statement', 'binary_label'])
    
    X = df['statement']
    y = df['binary_label'].astype(int)
    
    return X, y

def evaluate_model(model, X_train, y_train, X_test, y_test, model_name="Model"):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    try:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)[:, 1]
        else:
            probs = model.decision_function(X_test)
        auc_val = roc_auc_score(y_test, probs)
    except Exception:
        auc_val = 0.0
        
    print(f"--- {model_name} Results ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"AUC:       {auc_val:.4f}\n")
    return acc

class GeneticAlgorithmFS:
    def __init__(self, model, X_train, y_train, X_test, y_test, pop_size=200, n_features=5000, mutation_rate=0.03, generations=50):
        self.model = model
        # Convert to CSC format for fast column slicing
        self.X_train = X_train.tocsc()
        self.y_train = y_train
        self.X_test = X_test.tocsc()
        self.y_test = y_test
        self.pop_size = pop_size
        self.n_features = n_features
        self.mutation_rate = mutation_rate
        self.generations = generations
        
    def fitness(self, chromosome):
        selected_features = np.where(chromosome == 1)[0]
        if len(selected_features) == 0:
            return 0.0
            
        X_train_sel = self.X_train[:, selected_features]
        X_test_sel = self.X_test[:, selected_features]
        
        self.model.fit(X_train_sel, self.y_train)
        preds = self.model.predict(X_test_sel)
        return accuracy_score(self.y_test, preds)
        
    def tournament_selection(self, fitness_scores, k=3):
        selected_indices = random.sample(range(len(fitness_scores)), k)
        best_idx = selected_indices[0]
        for idx in selected_indices[1:]:
            if fitness_scores[idx] > fitness_scores[best_idx]:
                best_idx = idx
        return best_idx
        
    def crossover(self, parent1, parent2):
        crossover_point = random.randint(1, self.n_features - 2)
        offspring1 = np.concatenate((parent1[:crossover_point], parent2[crossover_point:]))
        offspring2 = np.concatenate((parent2[:crossover_point], parent1[crossover_point:]))
        return offspring1, offspring2
        
    def mutate(self, chromosome):
        for i in range(self.n_features):
            if random.random() < self.mutation_rate:
                chromosome[i] = 1 - chromosome[i]
        return chromosome

    def run(self):
        print(f"Starting GA: pop_size={self.pop_size}, generations={self.generations}, mutation_rate={self.mutation_rate}")
        # Initialize population randomly with 0s and 1s
        population = [np.random.randint(0, 2, self.n_features) for _ in range(self.pop_size)]
        
        best_overall_fitness = 0
        best_overall_chromosome = None
        
        for generation in range(self.generations):
            start_time = time.time()
            
            # Evaluate fitness for the whole population
            fitness_scores = []
            for chromo in population:
                fit_val = self.fitness(chromo)
                fitness_scores.append(fit_val)
                
            # Find best in current generation
            max_fitness_idx = np.argmax(fitness_scores)
            gen_best_fitness = fitness_scores[max_fitness_idx]
            
            if gen_best_fitness > best_overall_fitness:
                best_overall_fitness = gen_best_fitness
                best_overall_chromosome = population[max_fitness_idx]
                
            print(f"Generation {generation + 1}/{self.generations} - Best Fitness: {gen_best_fitness:.4f} (Time: {time.time()-start_time:.1f}s)")
            
            # Selection, Crossover, Mutation to create next generation
            new_population = []
            for _ in range(self.pop_size // 2):
                p1_idx = self.tournament_selection(fitness_scores)
                p2_idx = self.tournament_selection(fitness_scores)
                parent1 = population[p1_idx]
                parent2 = population[p2_idx]
                
                offspring1, offspring2 = self.crossover(parent1, parent2)
                
                offspring1 = self.mutate(offspring1)
                offspring2 = self.mutate(offspring2)
                
                new_population.extend([offspring1, offspring2])
                
            population = new_population
            
        print("\nGA Completed!")
        print(f"Best Overall Accuracy via GA: {best_overall_fitness:.4f}")
        return best_overall_chromosome, best_overall_fitness

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fake News Detection with GA")
    parser.add_argument('--run_ga', action='store_true', help="Run Genetic Algorithm for Feature Selection")
    parser.add_argument('--classifier', type=str, default='nb', choices=['nb', 'svm', 'lr', 'rf'], help="Classifier to use as fitness function")
    parser.add_argument('--pop_size', type=int, default=20, help="Population size for GA (paper used 200, but 20 is faster for testing)")
    parser.add_argument('--generations', type=int, default=5, help="Generations for GA (paper used 50, but 5 is faster for testing)")
    args = parser.parse_args()

    # Create workspace path independent setup
    if not os.path.exists('dataset/train.tsv'):
        # Trying relative to script path
        os.chdir(os.path.dirname(os.path.abspath(__file__)))

    X, y = load_and_preprocess_data()
    if X is None:
        exit()
        
    print("TF-IDF Vectorization (Max Features: 5000)...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    X_tfidf = vectorizer.fit_transform(X)
    
    # Paper uses 33% test size
    X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.33, random_state=42)
    
    models = {
        'nb': MultinomialNB(),
        'svm': SVC(kernel='rbf', probability=True),
        'lr': LogisticRegression(max_iter=1000),
        'rf': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    if not args.run_ga:
        print("\nEvaluating Baseline Models (Without GA Feature Selection)...\n")
        for name, model in models.items():
            evaluate_model(model, X_train, y_train, X_test, y_test, model_name=name.upper())
    else:
        print(f"\nRunning Genetic Algorithm Feature Selection with {args.classifier.upper()} as Fitness Function")
        model = models[args.classifier]
        ga = GeneticAlgorithmFS(model, X_train, y_train, X_test, y_test, 
                                pop_size=args.pop_size, n_features=5000, 
                                mutation_rate=0.03, generations=args.generations)
        best_features, best_acc = ga.run()
        print(f"Selected {np.sum(best_features)} features out of 5000.")
