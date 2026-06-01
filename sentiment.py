import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

def main():
    print("1. Loading Product Review Data...")
    # Synthetic reviews for demonstration
    reviews = [
        "I love this product, it works perfectly!", 
        "Terrible experience, broke after one use.",
        "Decent quality for the price, I am satisfied.",
        "Absolutely fantastic, highly recommend to everyone.",
        "Worst purchase ever, completely useless.",
        "It's okay, not great but not bad either.",
        "Amazing! Exceeded all my expectations.",
        "Do not buy this, it is a total scam.",
        "Very fast shipping and good quality.",
        "The customer service was horrible."
    ] * 50  # Multiply to create a dataset of 500 samples

    # 1: Positive, 0: Negative
    labels = [1, 0, 1, 1, 0, 1, 1, 0, 1, 0] * 50  

    df = pd.DataFrame({'review': reviews, 'sentiment': labels})

    print("2. Splitting Data...")
    X_train, X_test, y_train, y_test = train_test_split(df['review'], df['sentiment'], test_size=0.2, random_state=42)

    print("3. Building NLP Pipeline (TF-IDF + Naive Bayes)...")
    model = make_pipeline(TfidfVectorizer(stop_words='english'), MultinomialNB())
    model.fit(X_train, y_train)

    print("4. Evaluating Model...")
    preds = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print("\nClassification Report:\n", classification_report(y_test, preds))

    print("5. Testing with brand new custom text...")
    new_reviews = [
        "This is the best thing I've ever bought, totally worth it!", 
        "Awful product, I am returning it tomorrow."
    ]
    predictions = model.predict(new_reviews)
    
    for review, pred in zip(new_reviews, predictions):
        sentiment = "Positive" if pred == 1 else "Negative"
        print(f"Review: '{review}' -> Prediction: {sentiment}")

if __name__ == "__main__":
    main()
