from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction_text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# 1. Data contoh
# Label:
#  - "safe"       : query dianggap aman
#  - "vulnerable" : query mengandung pola SQL injection (misalnya OR 1=1, dsb.)
data = [
    ("SELECT * FROM users WHERE id = 1", "safe"),
    ("SELECT * FROM users WHERE id = 1 OR 1=1", "vulnerable"),
    ("SELECT name, age FROM users WHERE name = 'John'", "safe"),
    ("SELECT name FROM users WHERE name = '' OR '1'='1'", "vulnerable"),
    ("INSERT INTO users (name, email) VALUES ('Paul', 'paul@example.com')", "safe"),
    ("INSERT INTO users (name, email) VALUES ('', ' OR 1=1 --')", "vulnerable"),
    ("DELETE FROM users WHERE id = 1", "safe"),
    ("DELETE FROM users WHERE id = 1 OR 1=1", "vulnerable"),
]

# Pisahkan query dan label
queries = [x[0] for x in data]
labels = [x[1] for x in data]

# 2. Encoding label dan vektorisasi teks
label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)
# label_encoder.classes_ -> array(['safe', 'vulnerable'], dtype='<U10')

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(queries).toarray()
# 3. Split train/test

X_train, X_test, y_train, y_test = train_test_split(
    X,
    labels_encoded,
    test_size=0.25,          # 25% data untuk test
    random_state=42,
    stratify=labels_encoded, # menjaga proporsi kelas
)



# 4. Definisi & training model
#    Di sini kita pakai Logistic Regression dari scikit-learn
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 5. Evaluasi di test set
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# 6. Fungsi prediksi untuk query baru
def predict_vulnerability(query: str):
    """
    Mengembalikan (label, confidence) untuk sebuah query SQL.

    label      : 'safe' atau 'vulnerable'
    confidence : probabilitas (0.0 - 1.0) untuk label yang diprediksi
    """
    # Vektorisasi query baru dengan vectorizer yang sama
    query_vec = vectorizer.transform([query]).toarray()

    # Prediksi kelas dan probabilitas
    probs = model.predict_proba(query_vec)[0]  # array seperti [p_safe, p_vulnerable]
    pred_idx = probs.argmax()

    label_str = label_encoder.inverse_transform([pred_idx])[0]
    confidence = float(probs[pred_idx])

    return label_str, confidence



# 7. Contoh pemakaian (test cases)

example_queries = [
    # Test cases dari data awal
    "SELECT * FROM users WHERE id = 1",
    "SELECT * FROM users WHERE id = 1 OR 1=1",
    "SELECT name FROM users WHERE name = '' OR '1'='1'",
    "DELETE FROM users WHERE id = 5 OR 1=1",
    "INSERT INTO users (name, email) VALUES ('Alice', 'alice@example.com')",

    # Tambahan test cases
    "SELECT * FROM products WHERE price = 100",
    "SELECT * FROM products WHERE price = 0 OR 1=1",
    "UPDATE users SET name = 'Admin' WHERE id = 1",
    "UPDATE users SET name = '' WHERE id = 1 OR 1=1",
]

print("\n=== Contoh Prediksi ===")
for q in example_queries:
    label, conf = predict_vulnerability(q)
    print(f"Query: {q}\n  -> Predicted: {label} (confidence: {conf:.2f})\n")
