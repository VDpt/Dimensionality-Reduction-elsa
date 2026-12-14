"""
=============================================================================
  Algorithm: Linear Discriminant Analysis (LDA)
  Type:      Supervised Dimensionality Reduction
=============================================================================
  Dataset:   Student Math and Physics scores with Pass / Fail labels
  Goal:      Reduce two features to one linear discriminant and visualise
             how well LDA separates the two classes.
=============================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# -----------------------------------------------------------------------------
# 1. Create dataset
# -----------------------------------------------------------------------------
data = {
    'Math':    [90, 85, 40, 35, 95, 45],
    'Physics': [85, 80, 45, 40, 90, 50],
}
students = ['A', 'B', 'C', 'D', 'E', 'F']
y = ['Pass', 'Pass', 'Fail', 'Fail', 'Pass', 'Fail']

df = pd.DataFrame(data, index=students)

print("=" * 50)
print("Original Dataset (2 features + class label)")
print("=" * 50)
print(df.assign(Result=y))

# -----------------------------------------------------------------------------
# 2. Standardise features
# -----------------------------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# -----------------------------------------------------------------------------
# 3. Apply LDA — reduce to 1 linear discriminant
#    Maximum components = number of classes − 1 = 2 − 1 = 1
# -----------------------------------------------------------------------------
lda = LinearDiscriminantAnalysis(n_components=1)
reduced_data = lda.fit_transform(X_scaled, y)

# -----------------------------------------------------------------------------
# 4. Display reduced dataset
# -----------------------------------------------------------------------------
result = pd.DataFrame(reduced_data, columns=['LD1'], index=students)
result['Result'] = y

print("\n" + "=" * 50)
print("Reduced Dataset (1 linear discriminant)")
print("=" * 50)
print(result)

# -----------------------------------------------------------------------------
# 5. Display explained variance ratio
# -----------------------------------------------------------------------------
print("\n" + "=" * 50)
print("Explained Variance Ratio")
print("=" * 50)
print(f"  LD1: {lda.explained_variance_ratio_[0] * 100:.2f} %")

# -----------------------------------------------------------------------------
# 6. Visualise LD1 scores on a number line
#    Pass and Fail students should land on opposite sides.
# -----------------------------------------------------------------------------
colors = {'Pass': 'steelblue', 'Fail': 'tomato'}

plt.figure(figsize=(8, 3))
for student in students:
    ld1_val = result.loc[student, 'LD1']
    label   = result.loc[student, 'Result']
    plt.scatter(ld1_val, 0, color=colors[label], s=120, zorder=3)
    plt.annotate(
        f"{student} ({label})",
        (ld1_val, 0),
        textcoords="offset points",
        xytext=(0, 12),
        ha='center',
        fontsize=9,
    )

plt.axvline(0, color='grey', linewidth=0.8, linestyle='--')
plt.axhline(0, color='black', linewidth=1)
plt.yticks([])
plt.xlabel('Linear Discriminant 1 (LD1)')
plt.title('LDA — Student Pass / Fail Classification (2 features → 1 component)')

# Legend
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='steelblue',
           markersize=10, label='Pass'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='tomato',
           markersize=10, label='Fail'),
]
plt.legend(handles=legend_elements, loc='upper right')
plt.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.show()
