# Implementation-of-K-Means-Clustering-for-Customer-Segmentation

## AIM:
To write a program to implement the K Means Clustering for Customer Segmentation.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm

1.Initialize K cluster centroids randomly from the dataset.

2.Assign each customer to the nearest centroid based on distance (e.g., Euclidean).

3.Recalculate centroids as the mean of all assigned points in each cluster.

4.Repeat assignment and centroid update until centroids do not change.

5.Output final clusters representing customer segments.


## Program:
# Program to implement the K Means Clustering for Customer Segmentation.
# Developed by: THARUN G
# RegisterNumber:  212224250019
```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

data = pd.read_csv(r"C:\Users\acer\Downloads\CustomerData.csv")

print(data.head())
print(data.columns)
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = data[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

inertia_values = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)  # Explicit n_init to suppress warning
    kmeans.fit(X_scaled)
    inertia_values.append(kmeans.inertia_)
    
plt.figure(figsize=(8, 4))
plt.plot(range(1, 11), inertia_values, marker='o', linestyle='-')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal Number of Clusters')
plt.show()

optimal_clusters = 4
kmeans = KMeans(n_clusters=optimal_clusters, random_state=42, n_init=10)  # Explicit n_init
kmeans.fit(X_scaled)

data['Cluster'] = kmeans.labels_

sil_score = silhouette_score(X_scaled, kmeans.labels_)
print(f'Silhouette Score: {sil_score}')

print("\nName: BALAMURUGAN.K")
print("Reg No.: 212225040042\n")
plt.figure(figsize=(10, 6))
sns.scatterplot(data=data,x='Annual Income (k$)',y='Spending Score (1-100)',hue='Cluster', palette='viridis',s=100,alpha=0.7)
plt.title('Customer Segmentation based on Annual Income and Spending Score')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend(title='Cluster')
plt.show()

```

## Output:
<img width="661" height="169" alt="WhatsApp Image 2026-05-18 at 9 38 20 AM" src="https://github.com/user-attachments/assets/8e7ceded-f6fb-4d74-98cc-5c648eb74f6a" />
<img width="733" height="390" alt="WhatsApp Image 2026-05-18 at 9 33 03 AM" src="https://github.com/user-attachments/assets/1778ade9-db5f-47dd-b7ab-e05eaae3e8ee" />
<img width="928" height="566" alt="WhatsApp Image 2026-05-18 at 9 33 21 AM" src="https://github.com/user-attachments/assets/92c10f31-d898-4878-b3f7-dfa6412a2aaf" />


## Result:
Thus the program to implement the K Means Clustering for Customer Segmentation is written and verified using python programming.
