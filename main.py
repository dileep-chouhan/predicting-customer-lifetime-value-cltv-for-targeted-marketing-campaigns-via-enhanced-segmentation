import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
num_customers = 500
data = {
    'CustomerID': range(1, num_customers + 1),
    'Recency': np.random.randint(1, 365, num_customers),  # Days since last purchase
    'Frequency': np.random.poisson(5, num_customers),  # Number of purchases
    'MonetaryValue': np.random.exponential(scale=100, size=num_customers)  # Average purchase value
}
df = pd.DataFrame(data)
# --- 2. Data Preprocessing and Feature Engineering ---
# Calculate RFM values (Recency, Frequency, MonetaryValue)
df['Recency'] = 365 - df['Recency'] #Transform Recency to be higher for more recent customers.
rfm = df[['Recency', 'Frequency', 'MonetaryValue']]
# Scale the RFM features
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)
# --- 3. Customer Segmentation using K-Means Clustering ---
# Determine optimal number of clusters (e.g., using the elbow method - simplified here)
kmeans = KMeans(n_clusters=3, random_state=42) #Choosing 3 clusters as an example.  More sophisticated methods could be used.
df['Cluster'] = kmeans.fit_predict(rfm_scaled)
# --- 4. Analysis and Visualization ---
# Analyze cluster characteristics
cluster_means = rfm.groupby(df['Cluster']).mean()
print("Cluster Means (Recency, Frequency, MonetaryValue):")
print(cluster_means)
# Visualize clusters (example: scatter plot of Recency vs. MonetaryValue)
plt.figure(figsize=(10, 6))
sns.scatterplot(x='Recency', y='MonetaryValue', hue='Cluster', data=df, palette='viridis')
plt.title('Customer Segmentation based on Recency and MonetaryValue')
plt.xlabel('Recency (Days)')
plt.ylabel('Monetary Value')
plt.grid(True)
plt.tight_layout()
# Save the plot to a file
output_filename = 'customer_segmentation.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")
#Further analysis could involve calculating CLTV for each segment using appropriate models.  This example focuses on the segmentation aspect.