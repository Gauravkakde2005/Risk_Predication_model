import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

from load_data import load_healthrisk
from preprocess import preprocess

if __name__ == "__main__":
    df = load_healthrisk()
    df, le, label_map = preprocess(df)

    X = df['text']
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1,2), max_features=20000)),
        ('clf', LogisticRegression(max_iter=2000, class_weight='balanced', solver='saga', multi_class='multinomial'))
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print(classification_report(y_test, y_pred, target_names=le.classes_))
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(pipeline, "models/tfidf_logreg.pkl")
    joblib.dump(le, "models/label_encoder.pkl")
