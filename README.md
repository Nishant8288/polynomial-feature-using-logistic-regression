# polynomial-feature-using-logistic-regression
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Student marks dataset (Math, Science)
marks = np.array([
    [40, 45],
    [42, 43],
    [50, 55],
    [52, 53],
    [60, 65],
    [62, 63],
    [80, 85],
    [78, 82],
    [90, 88],
    [85, 87]
])

# Create K-Means model with 3 clusters
kmeans = KMeans(n_clusters=3, random_state=0)

# Train the model
kmeans.fit(marks)

# Get cluster labels
labels = kmeans.labels_

print("Student Cluster Groups:")
print(labels)

# Get cluster centers
print("\nCluster Centers:")
print(kmeans.cluster_centers_)

# Visualization of clusters
plt.scatter(marks[:,0], marks[:,1], c=labels, cmap='viridis', s=100)

# Plot cluster centers
centers = kmeans.cluster_centers_
plt.scatter(centers[:,0], centers[:,1], c='red', s=200, marker='X')

plt.title("Student Marks Clustering using K-Means")
plt.xlabel("Math Marks")
plt.ylabel("Science Marks")

plt.show()
