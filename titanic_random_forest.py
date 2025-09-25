# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

train_data = pd.read_csv(r"C:\Users\HP\Downloads\titanic\train.csv")

train_data = train_data.drop(columns=['Cabin', 'Ticket', 'Name', 'PassengerId'])
le = LabelEncoder()
train_data['Sex'] = le.fit_transform(train_data['Sex'])
train_data['Embarked'] = le.fit_transform(train_data['Embarked'].fillna(train_data['Embarked'].mode()[0]))

# Fill missing Age values with median
train_data['Age'].fillna(train_data['Age'].median(), inplace=True)

X = train_data.drop('Survived', axis=1)
y = train_data['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

sample_df = pd.DataFrame([{
    'Pclass': 3,
    'Sex': 1,
    'Age': 22,
    'SibSp': 1,
    'Parch': 0,
    'Fare': 7.25,
    'Embarked': 2
}])

# Scale and predict
sample_scaled = scaler.transform(sample_df)
prediction = model.predict(sample_scaled)
print("Prediction: Survived" if prediction[0] == 1 else "Prediction: Not Survived")
