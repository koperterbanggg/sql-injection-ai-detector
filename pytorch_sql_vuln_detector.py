import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer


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

queries = [x[0] for x in data]
labels = [x[1] for x in data]


label_encoder = LabelEncoder()
labels = label_encoder.fit_transform(labels)


vectorizer = CountVectorizer()
X = vectorizer.fit_transform(queries).toarray()


X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)


class SQLVulnerabilityDetector(nn.Module):
    def __init__(self, input_size):
        super(SQLVulnerabilityDetector, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


input_size = X_train.shape[1]
model = SQLVulnerabilityDetector(input_size)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.LongTensor(y_train)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.LongTensor(y_test)

# Training loop
num_epochs = 20
for epoch in range(num_epochs):
    # Forward pass
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)

    # Backward pass and optimization
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

# Tes model
with torch.no_grad():
    outputs = model(X_test_tensor)
    _, predicted = torch.max(outputs, 1)
    total = y_test_tensor.size(0)
    correct = (predicted == y_test_tensor).sum().item()

    print(f'Accuracy of the model on test queries: {100 * correct / total:.2f}%')

# contoh usage
def predict_vulnerability(query):
    query_vec = vectorizer.transform([query]).toarray()
    query_tensor = torch.FloatTensor(query_vec)
    with torch.no_grad():
        output = model(query_tensor)
        _, predicted = torch.max(output, 1)
        return "vulnerable" if predicted.item() == 1 else "safe"

# Tes new query
new_query = "SELECT * FROM users WHERE id = 1 OR 1=1"
print(f'The query "{new_query}" is predicted as {predict_vulnerability(new_query)}')
