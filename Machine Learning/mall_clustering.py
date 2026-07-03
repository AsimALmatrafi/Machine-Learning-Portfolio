import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('Mall_Customers.csv')
df = df.drop('CustomerID', axis=1)
df['Genre'] = df['Genre'].map({'Male': 1, 'Female': 0})

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

k_values = [2, 3, 4, 5]
inertias = []
print("Cost Function (Inertia) for Mall Customers:")
for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    print(f"K = {k} -> Inertia = {kmeans.inertia_:.2f}")

plt.plot(k_values, inertias, 'bo-')
plt.xlabel('Number of clusters (K)')
plt.ylabel('Inertia (Cost Function)')
plt.title('Elbow Method - Mall Customers')
plt.grid(True)
plt.show()