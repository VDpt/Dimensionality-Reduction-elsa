"""
=============================================================================
  Algorithm: Principal Component Analysis (PCA)
  Type:      Unsupervised Dimensionality Reduction
=============================================================================
  Dataset:   Student academic scores (Math, Physics, Chemistry, Biology)
  Goal:      Reduce four features to two principal components and visualise.
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# -----------------------------------------------------------------------------
# 1. Create dataset
# -----------------------------------------------------------------------------
data = {
    'Math':      [90, 70, 95, 60, 85],
    'Physics':   [85, 75, 90, 65, 80],
    'Chemistry': [88, 72, 92, 62, 86],
    'Biology':   [80, 78, 88, 68, 82],
}
students = ['A', 'B', 'C', 'D', 'E']

df = pd.DataFrame(data, index=students)

print("=" * 50)
print("Original Dataset (4 features)")
print("=" * 50)
print(df)

# -----------------------------------------------------------------------------
# 2. Standardise the data
#    PCA is sensitive to scale, so we bring all features to mean=0, std=1.
# -----------------------------------------------------------------------------
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

# -----------------------------------------------------------------------------
# 3. Apply PCA — reduce to 2 principal components
# -----------------------------------------------------------------------------
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(scaled_data)

# -----------------------------------------------------------------------------
# 4. Display reduced dataset
# -----------------------------------------------------------------------------
result = pd.DataFrame(reduced_data, columns=['PC1', 'PC2'], index=students)

print("\n" + "=" * 50)
print("Reduced Dataset (2 principal components)")
print("=" * 50)
print(result)

# -----------------------------------------------------------------------------
# 5. Display explained variance
#    Shows how much of the original information each component keeps.
# -----------------------------------------------------------------------------
print("\n" + "=" * 50)
print("Explained Variance Ratio")
print("=" * 50)
for i, ratio in enumerate(pca.explained_variance_ratio_, start=1):
    print(f"  PC{i}: {ratio * 100:.2f} %")
print(f"  Total: {pca.explained_variance_ratio_.sum() * 100:.2f} %")

# -----------------------------------------------------------------------------
# 6. Visualise the result
# -----------------------------------------------------------------------------
plt.figure(figsize=(7, 5))
plt.scatter(result['PC1'], result['PC2'], color='steelblue', s=100, zorder=3)

for student in students:
    plt.annotate(
        student,
        (result.loc[student, 'PC1'], result.loc[student, 'PC2']),
        textcoords="offset points",
        xytext=(8, 5),
        fontsize=11,
    )

plt.axhline(0, color='grey', linewidth=0.8, linestyle='--')
plt.axvline(0, color='grey', linewidth=0.8, linestyle='--')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA — Student Academic Scores (4 features → 2 components)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
