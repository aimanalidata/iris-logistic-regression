import pandas as pd
from sklearn.linear_model import LogisticRegression
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Loading the dataset and Displaying first few rows
iris_data = pd.read_csv('Iris.csv')
# Split the dataset into Features (X) and Labels (Y)
X = iris_data.drop(columns=['Id','Species'])
Y = iris_data['Species']
# Split the data into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2, random_state=42)
# Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# Create a ML model
model = LogisticRegression()
# train the model
model.fit(X_train_scaled, Y_train)
# Evaluate the model on the testing set
Y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(Y_test, Y_pred)
print("Accuracy:", accuracy)
# Smaple new data for prediction
new_data = np.array([[5.1, 3.5, 1.4, 0.2],
                     [6.3, 2.9, 5.6, 1.8],
                     [4.9, 3.0, 1.4, 0.2]])
# Standardize the new data 
new_data_scaled = scaler.transform(new_data)
# make prediction
predictions = model.predict(new_data_scaled)
# display the predicted class
print("Prediction:", predictions)