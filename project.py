from sklearn.feature_selection import chi2, SelectKBest, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from ucimlrepo import fetch_ucirepo
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import joblib


# 1. Load Dataset

heart_disease = fetch_ucirepo(id=45)

# Data as pandas DataFrames
x = heart_disease.data.features
y = heart_disease.data.targets

# Metadata
print(heart_disease.metadata)

# Variable info
print(heart_disease.variables)


# 2. Data Cleaning

# Combine and check missing values
df = pd.concat([x, y], axis=1)
print(df.isnull().sum())

# Drop rows with missing data
df = df.dropna().reset_index(drop=True)
df_pipeline=df
categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
df = df.astype(int)

# Standardize numeric features
numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']
scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])


# 3. Data Visualization

# Histograms
df.hist(bins=30, figsize=(15, 10))
plt.suptitle("Feature Distributions")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 8))
corr = df.corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

# Boxplots
plt.figure(figsize=(12, 6))
sns.boxplot(data=df)
plt.xticks(rotation=45)
plt.title("Boxplots for Numerical Features")
plt.show()

x = df.drop(columns=['num'])
y = df['num']
# 4. PCA



# Apply PCA on scaled data
pca = PCA()
X_pca = pca.fit_transform(x)

# Explained variance
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print("Explained variance ratio per component:")
print(explained_variance)
print("\nCumulative explained variance:")
print(cumulative_variance)

# Plot variance per component
plt.figure(figsize=(8, 5))
plt.bar(range(1, len(explained_variance) + 1), explained_variance, alpha=0.5, align='center',
        label='Individual explained variance')
plt.step(range(1, len(cumulative_variance) + 1), cumulative_variance, where='mid',
         label='Cumulative explained variance')
plt.xlabel('Principal Component Index')
plt.ylabel('Explained Variance Ratio')
plt.title('PCA Explained Variance')
plt.legend(loc='best')
plt.show()

# Decide optimal number of components (keep ≥95% variance)
optimal_components = np.argmax(cumulative_variance >= 0.95) + 1
print(f"Optimal number of components for 95% variance: {optimal_components}")

# Apply PCA with optimal components
pca_opt = PCA(n_components=optimal_components)
X_pca_opt = pca_opt.fit_transform(x)

# Save PCA-transformed dataset
pca_columns = [f'PC{i+1}' for i in range(optimal_components)]
df_pca = pd.DataFrame(X_pca_opt, columns=pca_columns)
df_pca.to_csv('pca_transformed_dataset.csv', index=False)
print("PCA-transformed dataset saved as 'pca_transformed_dataset.csv'.")



# 5. Random Forest Feature Importance
rf = RandomForestClassifier(random_state=42)
rf.fit(x, y)

importances = rf.feature_importances_
features = x.columns

feat_imp_df = pd.DataFrame({'Feature': features, 'Importance': importances})
feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False)

# Plot feature importance
plt.figure(figsize=(10, 6))
plt.barh(feat_imp_df['Feature'], feat_imp_df['Importance'])
plt.xlabel('Feature Importance')
plt.title('Random Forest Feature Importance')
plt.gca().invert_yaxis()
plt.show()


# 6. Recursive Feature Elimination (RFE)

model = LogisticRegression(max_iter=1000)
rfe = RFE(estimator=model, n_features_to_select=5)
rfe.fit(x, y)

selected_features = x.columns[rfe.support_]
print("Selected features (RFE):", list(selected_features))


# 7. Chi-Square Test

categorical_features = [col for col in x.columns if col not in numeric_cols]
X_categorical = x[categorical_features]

chi2_selector = SelectKBest(chi2, k=5)
X_kbest = chi2_selector.fit_transform(X_categorical, y)

selected_cols = X_categorical.columns[chi2_selector.get_support()]
print("Top chi-square selected features:", list(selected_cols))


# Top 5 categorical from Chi-Square
cat_top5 = list(selected_cols)

# Random Forest importance for numerical only
numeric_importance = pd.DataFrame({
    'Feature': numeric_cols,
    'Importance': [importances[list(x.columns).index(col)] for col in numeric_cols]
}).sort_values(by='Importance', ascending=False)

num_top5 = numeric_importance['Feature'].head(3).tolist()

# Merge both lists
final_selected_features = list(set(cat_top5 + num_top5))

print("Final selected features:", final_selected_features)

# Filter dataset
X_final = x[final_selected_features]


# 2.4 Model Training & Evaluation

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

# Split dataset (using final selected features)
X_train, X_test, y_train, y_test = train_test_split(X_final, y, test_size=0.2, random_state=42)

# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

# Train and evaluate each model
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average='weighted'),
        "Recall": recall_score(y_test, y_pred, average='weighted'),
        "F1 Score": f1_score(y_test, y_pred, average='weighted')
    })
    
    print(f"\n{name} Classification Report:")
    print(classification_report(y_test, y_pred))

# Convert results to DataFrame
results_df = pd.DataFrame(results)

# Display results
print("\nModel Performance Comparison:")
print(results_df)

# Plot comparison
plt.figure(figsize=(10, 6))
for metric in ["Accuracy", "Precision", "Recall", "F1 Score"]:
    plt.plot(results_df["Model"], results_df[metric], marker='o', label=metric)

plt.title("Model Performance Comparison")
plt.xlabel("Model")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.legend()
plt.grid(True)
plt.show()

from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics import adjusted_rand_score, silhouette_score

# Use the final selected features for clustering (X_final)
X_cluster = X_final.copy()


# 1. K-Means Clustering


# Elbow Method to find optimal K
inertia = []
k_range = range(1, 11)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_cluster)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(k_range, inertia, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k in K-Means')
plt.show()

# Choose k based on elbow plot 
optimal_k = 6
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
cluster_labels = kmeans.fit_predict(X_cluster)

# Silhouette Score for chosen k
sil_score = silhouette_score(X_cluster, cluster_labels)
print(f"Silhouette Score for k={optimal_k}: {sil_score:.3f}")


# 2. Hierarchical Clustering


# Compute linkage matrix
linked = linkage(X_cluster, method='ward')

plt.figure(figsize=(12, 6))
dendrogram(linked,
           orientation='top',
           distance_sort='descending',
           show_leaf_counts=False)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Samples")
plt.ylabel("Distance")
plt.show()


# 3. Compare Clusters with Actual Labels


# Adjusted Rand Index to compare clustering with true labels (y)
ari_kmeans = adjusted_rand_score(y, cluster_labels)
print(f"Adjusted Rand Index (K-Means vs True Labels): {ari_kmeans:.3f}")

# For hierarchical clustering, we can also form flat clusters by cutting dendrogram
from scipy.cluster.hierarchy import fcluster

# Cut dendrogram to form clusters (same number as kmeans)
hier_clusters = fcluster(linked, t=optimal_k, criterion='maxclust')

ari_hier = adjusted_rand_score(y, hier_clusters)
print(f"Adjusted Rand Index (Hierarchical vs True Labels): {ari_hier:.3f}")

# Optional: visualize cluster assignment distribution vs actual labels
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.countplot(x=cluster_labels)
plt.title('K-Means Cluster Distribution')

plt.subplot(1,2,2)
sns.countplot(x=y)
plt.title('Actual Heart Disease Labels')
plt.show()


from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

# Define hyperparameter grids for each model
param_grids = {
    "Logistic Regression": {
        'C': [0.01, 0.1, 1, 10, 100],
        'penalty': ['l2'],
        'solver': ['lbfgs', 'liblinear']
    },
    "Random Forest": {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 5, 10, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    },
    "SVM": {
        'C': [0.1, 1, 10, 100],
        'kernel': ['linear', 'rbf', 'poly'],
        'gamma': ['scale', 'auto']
    },
    "Gradient Boosting": {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7]
    }
}

# Choose search method: GridSearchCV or RandomizedSearchCV
search_method = GridSearchCV  # or RandomizedSearchCV

# Store best estimators and their performance
best_models = []
for model_name, model in models.items():
    print(f"\nTuning hyperparameters for {model_name}...")

    param_grid = param_grids[model_name]

    # If using RandomizedSearchCV, add n_iter and cv arguments
    if search_method == RandomizedSearchCV:
        search = search_method(model, param_distributions=param_grid, n_iter=10, cv=5, scoring='accuracy', random_state=42, n_jobs=-1)
    else:
        search = search_method(model, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1)

    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    # Evaluate on test set
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    best_models.append({
        "Model": model_name,
        "Best Parameters": search.best_params_,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"Best parameters for {model_name}: {search.best_params_}")
    print(f"Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}")

# Compare baseline vs tuned models
best_models_df = pd.DataFrame(best_models)
print("\nHyperparameter Tuning Results:")
print(best_models_df)

# Plot comparison with baseline (you can reuse baseline results from your previous section)
plt.figure(figsize=(12, 6))
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']

for metric in metrics:
    plt.plot(results_df['Model'], results_df[metric], marker='o', linestyle='--', label=f'Baseline {metric}')
    plt.plot(best_models_df['Model'], best_models_df[metric], marker='s', label=f'Tuned {metric}')

plt.title("Baseline vs Hyperparameter Tuned Model Performance")
plt.xlabel("Model")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.legend()
plt.grid(True)
plt.show()

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
import joblib

# Define categorical & numeric columns used for preprocessing
categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']
numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']

# Split dataset into features and target
X = df_pipeline.drop(columns=['num'])
y = df_pipeline['num']

# Train-test split (important to do before fitting)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Create preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols)
    ]
)

# Select best tuned model — example Gradient Boosting with tuned params
best_gb_params = {
    'n_estimators': 100,
    'learning_rate': 0.1,
    'max_depth': 3,
    'random_state': 42
}

best_model = GradientBoostingClassifier(**best_gb_params)

# Build pipeline: preprocessing + classifier
final_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', best_model)
])

# Fit pipeline on training data (preprocessing + model training)
final_pipeline.fit(X_train, y_train)

# Save the full pipeline for future use
joblib.dump(final_pipeline, 'best_heart_disease_pipeline.pkl')
print("Final pipeline saved as 'best_heart_disease_pipeline.pkl'")
