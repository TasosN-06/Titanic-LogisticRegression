#import lib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#read the file
train=pd.read_csv('titanic_train.csv')

#check some info
print (train.head())
print (train.info())
print (train.describe())

#see the sum of NaN 
print(train.isnull().sum())
sns.heatmap(train.isnull(),cbar=False,cmap='viridis')
plt.show()

#full all the gaps
train.drop('Cabin', axis=1, inplace=True)
train['Age'].fillna(train['Age'].mean(), inplace=True)
train['Embarked'].fillna(train['Embarked'].mode()[0], inplace=True)
print(train.isnull().sum())#check again 
print (train.info())#check again

#see everything is okay for train
sns.heatmap(train.isnull(), cbar=False, cmap='viridis')
plt.title("Missing Values After Cleaning")
plt.show()

#encoding
train = pd.get_dummies(train, columns=['Sex', 'Embarked'], drop_first=True)
print (train.head())

#exploring with diagrams
sns.countplot(x='Survived',data=train)
plt.title('Count of Survivors (0 = No, 1 = Yes)')
plt.show()

sns.countplot(x='Sex_male', hue='Survived', data=train)
plt.title('Survival by Gender')
plt.show()

sns.countplot(x='Pclass', hue='Survived', data=train)
plt.title('Survival by Passenger Class')
plt.show()

sns.boxplot(x='Survived', y='Age', data=train)
plt.title('Age Distribution by Survival')
plt.show()

#split train/test
from sklearn.model_selection import train_test_split
features = ['Pclass', 'Age', 'Fare', 'Sex_male', 'Embarked_S', 'Embarked_Q']
X = train[features]
y = train['Survived']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


#create and train
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

#see the results
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

y_pred = model.predict(X_test)

print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📈 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n🔍 Classification Report:\n", classification_report(y_test, y_pred))

#visualize Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Logistic Regression')
plt.show()












