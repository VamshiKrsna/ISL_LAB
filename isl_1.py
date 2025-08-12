from sklearn.datasets import load_iris 
import numpy as np 
import pandas as pd 


dataset = load_iris() 

features = dataset.data  
targets = dataset.target
print(f"Features : {features}")
print(f"Targets : {targets}")

df = pd.DataFrame(features, columns = dataset.feature_names) 

df['target'] = targets 

print(df) 

print(df.info())

print(df.describe())

# ============END OF PART-1======================

n_missing = int(0.1 * len(df)) 
print(n_missing)

missing_indices = np.random.choice(df.index, size = n_missing, replace = False)
print(missing_indices)

df.loc[missing_indices, 'sepal length (cm)'] = np.nan 


print("\n Missing Values per column : ")
print(df.isnull().sum()) 

mean_sepal_length = df['sepal length (cm)'].mean() 
print(mean_sepal_length)

df['sepal length (cm)'] = df['sepal length (cm)'].fillna(mean_sepal_length)

print("New Missing Values after filling : ")
print(df.isnull().sum()) 

print("Updated DataFrame with filled missing values : ")
print(df.head())

# ============END OF PART-2======================

df['sepal_area']  = df['sepal length (cm)'] * df['sepal width (cm)']
print(df['sepal_area'])

average_petal_length = df.groupby('target')['petal length (cm)'].mean() 
print("\n Average Petal Length (cm) for each target class : ")
print(average_petal_length) 


pivot_table = df.pivot_table(
    values = 'sepal_area', index = 'target', aggfunc = 'mean'
)

print("\n Pivot Table : ")

print(pivot_table)
# ============END OF PART-3======================

import matplotlib.pyplot as plt 

plt.hist(df["petal width (cm)"])

plt.show()

plt.pause(0.1)

plt.scatter(df['sepal length (cm)'], df['sepal width (cm)'])
# ============END OF PART-4======================

