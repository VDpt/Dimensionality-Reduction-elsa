"""
=============================================================================
  Dimensionality Reduction — Definitions & Descriptions
=============================================================================
  Techniques covered:
    1. Principal Component Analysis (PCA)   — Unsupervised
    2. Linear Discriminant Analysis  (LDA)  — Supervised

  Individual code files:
    09_pca.py
    10_lda.py
=============================================================================
"""


# =============================================================================
#  WHAT IS DIMENSIONALITY REDUCTION?
# =============================================================================
#
#  Dimensionality Reduction is a Machine Learning technique used to reduce
#  the number of features (variables / columns) in a dataset while preserving
#  the most important information.
#
#  In simple words: it removes unnecessary or redundant features to make a
#  dataset smaller, simpler, and easier to process.
#
#  Example — student dataset with 5 features:
#
#    Student | Study Hours | Attendance | Assignment | Exam Score | Result
#    --------|-------------|------------|------------|------------|-------
#    A       |      5      |    90 %    |     85     |     80     | Pass
#    B       |      2      |    50 %    |     45     |     40     | Fail
#    C       |      7      |    95 %    |     90     |     92     | Pass
#
#  Because Study Hours, Attendance, and Exam Score are highly correlated,
#  dimensionality reduction can combine them into fewer new components
#  without losing much information.
#
#    Before: Study Hours | Attendance | Assignment | Exam Score | Result
#    After:  Principal Component 1 | Principal Component 2
#
# =============================================================================
#  WHY USE DIMENSIONALITY REDUCTION?
# =============================================================================
#
#  1. Reduce complexity    — Makes datasets smaller and easier to understand.
#  2. Improve performance  — Less computation time for training.
#  3. Remove redundancy    — Eliminates repeated or correlated information.
#  4. Prevent overfitting  — Reduces noise and unnecessary information.
#  5. Visualization        — Enables plotting high-dimensional data in 2-D/3-D.
#  6. Reduce storage       — Requires less memory to store and process data.
#
# =============================================================================
#  ALGORITHM 1 — Principal Component Analysis (PCA)
#  Family: Unsupervised Dimensionality Reduction
# =============================================================================
#
#  Definition:
#    PCA transforms a dataset with many features into a smaller number of new
#    features called principal components, while preserving as much variance as
#    possible.  It does NOT use class labels.
#
#  How PCA works (step by step):
#    1. Collect data        — Load the dataset with multiple features.
#    2. Standardize data    — Put all features on a comparable scale.
#    3. Covariance matrix   — Identify relationships between features.
#    4. Eigendecomposition  — Find directions (eigenvectors) ranked by the
#                             amount of variance they capture (eigenvalue).
#    5. Select components   — Keep the top k components.
#    6. Transform data      — Project the original data onto those components.
#
#  Key properties:
#    - Unsupervised — does NOT use class labels.
#    - Objective: maximise variance.
#    - Number of components chosen by the user (up to number of features).
#    - New components are linear combinations of original features.
#
#  Advantages:
#    + Reduces the number of features.
#    + Removes some redundant information.
#    + Helps visualise complex datasets.
#    + Reduces computational costs.
#
#  Disadvantages:
#    - Some information may be lost.
#    - New components are hard to interpret directly.
#    - Sensitive to feature scaling.
#    - Captures linear relationships only.
#
#  Applications:
#    Image compression, face recognition, data visualisation,
#    medical data analysis, financial analysis, ML preprocessing.
#
# =============================================================================
#  ALGORITHM 2 — Linear Discriminant Analysis (LDA)
#  Family: Supervised Dimensionality Reduction
# =============================================================================
#
#  Definition:
#    LDA reduces the number of features while maximising the separation between
#    different classes.  Unlike PCA, it uses class labels during the reduction.
#
#  How LDA works (step by step):
#    1. Collect labeled data       — Load features AND class labels.
#    2. Calculate class means      — Compute the average values per class.
#    3. Within-class scatter (Sw)  — Measure spread of points inside each class.
#    4. Between-class scatter (Sb) — Measure spread between class means.
#    5. Discriminant directions    — Find axes that maximise Sb / Sw ratio.
#    6. Transform data             — Project data onto those directions.
#
#  Key properties:
#    - Supervised — USES class labels.
#    - Objective: maximise class separation.
#    - Maximum components = number of classes − 1.
#    - Works best when class boundaries are approximately linear.
#
#  Advantages:
#    + Improves class separation.
#    + Reduces the number of features.
#    + Useful for classification tasks.
#    + Uses class labels to find the most discriminative directions.
#
#  Disadvantages:
#    - Requires labeled data.
#    - Assumes classes share similar covariance matrices.
#    - Limited to linear class boundaries.
#    - Cannot produce more components than classes − 1.
#
#  Applications:
#    Face recognition, medical diagnosis, student performance classification,
#    pattern recognition, customer segmentation, fraud detection.
#
# =============================================================================
#  PCA vs LDA — COMPARISON TABLE
# =============================================================================
#
#  Feature                | PCA                           | LDA
#  -----------------------|-------------------------------|---------------------
#  Full name              | Principal Component Analysis  | Linear Discriminant
#                         |                               |   Analysis
#  Learning type          | Unsupervised                  | Supervised
#  Uses class labels      | No                            | Yes
#  Main objective         | Maximise variance             | Maximise class sep.
#  Main purpose           | Data compression              | Feature reduction
#                         |                               |   for discrimination
#  Max components         | Up to number of features      | Classes − 1
#  Typical application    | Visualisation / preprocessing | Classification
#
# =============================================================================
#  REAL-WORLD DIFFERENCE
# =============================================================================
#
#  PCA example:
#    A university wants to reduce 10 academic features into 2 components to
#    visualise student performance.  It does NOT need Pass/Fail labels.
#
#  LDA example:
#    A university wants to reduce 10 academic features into fewer components
#    to distinguish Pass vs Fail students.  It USES the known Pass/Fail labels.
#
# =============================================================================
#  See also:
#    09_pca.py  — full PCA code example
#    10_lda.py  — full LDA code example
# =============================================================================
