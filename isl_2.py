from sklearn.datasets import load_breast_cancer

data = load_breast_cancer() 

print(data)

features = data.data 
targets = data.target

print(features)
print(targets)

import pandas as pd
import numpy as np 

df = pd.DataFrame(features, columns = data.feature_names) 

print(df)

df['target']  = targets 

print(df)

print(df.describe())

from sklearn.model_selection import train_test_split 

X = df[:target] 
y = df[target] 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=101)


