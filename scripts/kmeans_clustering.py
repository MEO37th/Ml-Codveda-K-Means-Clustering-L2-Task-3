# Import libraries (tools for data and loading)
import pandas as pd  # For DataFrames
from sklearn.datasets import load_iris  # Loads Iris

# Load dataset (pulls into memory)
iris = load_iris()  # Bunch object with data

# Convert to DataFrame (organizes data)
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)  # Features only (unlabeled)

# Preview to understand (checks structure)
print("Shape (rows, columns):", df.shape)  # (150, 4)
print("\nColumns:", df.columns.tolist())  # Feature names
print("\nMissing values:\n", df.isnull().sum())  # All 0
print("\nSample rows:\n", df.head())  # First 5 rows

# Import scaler (for preprocessing)
from sklearn.preprocessing import StandardScaler  # Scales data

# Scale features (standardizes)
scaler = StandardScaler()  # Creates scaler
X_scaled = scaler.fit_transform(df)  # Fits and transforms (array)

# Convert back to DataFrame (for ease, optional but helpful)
df_scaled = pd.DataFrame(X_scaled, columns=df.columns)  # Scaled DataFrame

# Preview scaled (verifies)
print("\nScaled sample rows:\n", df_scaled.head())  # Values ~ -2 to 2

# Import KMeans and plotting (for elbow)
from sklearn.cluster import KMeans  # Clustering model
import matplotlib.pyplot as plt  # Plots

# Compute inertia for K=1 to 10 (finds elbow)
inertia = []  # Empty list for values
for k in range(1, 11):  # Loop K=1 to 10
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)  # Model for this K
    kmeans.fit(X_scaled)  # Fits to scaled data
    inertia.append(kmeans.inertia_)  # Adds inertia

# Plot elbow (visualizes)
plt.figure(figsize=(8, 6))  # Figure size
plt.plot(range(1, 11), inertia, marker='o')  # Line plot
plt.title('Elbow Method for Optimal K')  # Title
plt.xlabel('Number of Clusters (K)')  # X label
plt.ylabel('Inertia')  # Y label
plt.savefig('../data/elbow_plot.png')  # Saves in data
plt.close()  # Closes

# Print (confirms)
print("\nElbow plot saved as '../data/elbow_plot.png'. Look for bend ~ K=3.")

# Apply K-Means with optimal K=3 (groups data)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)  # Model
kmeans.fit(X_scaled)  # Fits

# Add clusters to DataFrame (for interpretation)
df['Cluster'] = kmeans.labels_  # 0,1,2 labels

# Preview (verifies clusters)
print("\nData with clusters:\n", df.head())
print("\nCluster sizes:\n", df['Cluster'].value_counts())  # ~50 each

# Import seaborn (enhanced plots)
import seaborn as sns  # For scatter

# Visualize clusters (2D plot)
plt.figure(figsize=(10, 6))  # Size
sns.scatterplot(x='petal length (cm)', y='petal width (cm)', data=df, hue='Cluster', palette='viridis')  # Scatter, color by cluster
plt.title('K-Means Clusters on Iris Data')  # Title
plt.savefig('../data/clusters_scatter.png')  # Saves
plt.close()

# Print (confirms)
print("Cluster scatter plot saved as '../data/clusters_scatter.png'")

# Interpret (compute means per cluster)
cluster_means = df.groupby('Cluster').mean()  # Averages features by cluster

# Print interpretation (explains)
print("\nCluster Means:\n", cluster_means)
print("\nInterpretation: Cluster 0: Small petals (setosa-like). Cluster 1: Medium (versicolor). Cluster 2: Large (virginica). K-Means found natural groups based on size.")