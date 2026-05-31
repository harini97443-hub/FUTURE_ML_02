import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Sample support ticket data
data = {
    'Ticket': [
        'System crash issue',
        'Password reset request',
        'Payment failed',
        'Unable to login',
        'Software installation error',
        'Refund request',
        'Network connectivity problem',
        'Account hacked'
    ],
    'Category': [
        'Technical',
        'Account',
        'Payment',
        'Account',
        'Technical',
        'Payment',
        'Technical',
        'Security'
    ]
}

# Create DataFrame
df = pd.DataFrame(data)

# Priority assignment logic
def assign_priority(ticket):
    high_keywords = ['crash', 'hacked', 'failed']
    medium_keywords = ['error', 'unable', 'problem']

    ticket = ticket.lower()

    if any(word in ticket for word in high_keywords):
        return 'High'
    elif any(word in ticket for word in medium_keywords):
        return 'Medium'
    else:
        return 'Low'

df['Priority'] = df['Ticket'].apply(assign_priority)

# Text vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['Ticket'])
y = df['Category']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Display ticket priorities
print("\nTicket Priorities:")
print(df[['Ticket', 'Priority']])

# Visualization
priority_counts = df['Priority'].value_counts()

plt.bar(priority_counts.index, priority_counts.values)
plt.xlabel("Priority Level")
plt.ylabel("Number of Tickets")
plt.title("Support Ticket Priority Distribution")
plt.show()