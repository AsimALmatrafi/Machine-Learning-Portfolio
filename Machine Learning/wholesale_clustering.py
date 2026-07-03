import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('Wholesale customers data.csv')
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

K_values = [2, 3, 4, 5]
inertias = []
print("Cost Function (Inertia) for Wholesale Customers:")
for k in K_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    print(f"K = {k} -> Inertia = {kmeans.inertia_:.2f}")

plt.plot(K_values, inertias, 'bo-', markersize=8, linewidth=2)
plt.xlabel('Number of clusters (K)')
plt.ylabel('Inertia (Cost Function)')
plt.title('Elbow Method for Wholesale Customers')
plt.grid(True)
plt.savefig('wholesale_elbow_plot.png', dpi=300, bbox_inches='tight')
plt.show()