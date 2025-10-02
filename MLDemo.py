import pandas as pd
from sklearn.linear_model import LogisticRegression

# Loading the dataset and Displaying first few rows
iris_data = pd.read_csv('Iris.csv')
print(iris_data.head())

# Split the dataset into Features (X) and Labels (Y)
X = iris_data.drop(columns=['Id','Species'])
print(X.head())
Y = iris_data['Species']
print(Y.head())

# create a ML model
model = LogisticRegression()

# train the model
model.fit(X.values, Y)

# predict using the trained model
prediction = model.predict([[4.6,3.5,3.5,2.2]])
print(prediction)