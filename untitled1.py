

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, roc_curve, auc, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from mrmr import mrmr_classif
from sklearn.base import clone

# ================= تنظیمات عمومی =================
plt.rcParams.update({

    "font.family": "Times New Roman",
    "font.size": 11,

    "axes.labelsize": 12,
    "axes.titlesize": 12,

    "xtick.labelsize": 10,
    "ytick.labelsize": 10,

    "legend.fontsize": 10,

    "lines.linewidth": 1.5,
    "axes.linewidth": 1,

    # Small figure size
    "figure.figsize": (1.55, 1.1),

    # High quality
    "savefig.dpi": 300,
    "figure.dpi": 600,

    # Remove extra white margins
    "savefig.bbox": "tight",

    # Better spacing
    "figure.autolayout": True,

    # Vector font handling
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


plt.savefig("fig.jpg", bbox_inches='tight')
sns.set_palette("colorblind")
# ================= 1. خواندن داده‌ها =================
path = "C:\\Users\\Dr. Khodsooz\\OneDrive\\Desktop\\"
df = pd.read_excel(path + "indexeswashing.xlsx").dropna().reset_index(drop=True)

# ================= 2. آماده‌سازی ستون‌های پایه =================
df["pollution"] = df["pollution"].str.lower()
df["humidity"] = df["humidity"].astype(int)

# ================= 3. برچسب‌گذاری =================
df["label"] = (
    (df["pollution"] == "heavy") |
    ((df["pollution"].isin(["light", "moderate"])) & (df["humidity"].isin([80, 90])))
).astype(int)

# ================= 4. انتخاب ویژگی‌ها =================
excluded_columns = ["pollution", "humidity", "label"]
features = df.drop(columns=excluded_columns).copy()
target = df["label"].copy()

# تبدیل همه ستون‌ها به numeric
for col in features.columns:
    features[col] = pd.to_numeric(features[col], errors='coerce')

# حذف NaN در features یا target
combined = pd.concat([features, target], axis=1).dropna().reset_index(drop=True)
features = combined[features.columns]
target = combined['label']

print("Features shape:", features.shape)
print("Target shape:", target.shape)

# ================= 5. استانداردسازی =================
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features.select_dtypes(include=[np.number]))

# ================= 6. انتخاب ویژگی mRMR =================
top_features_mrmr = mrmr_classif(X=features, y=target, K=4)
X_selected = features[top_features_mrmr].reset_index(drop=True)
target = target.reset_index(drop=True)
print("Top features selected by mRMR:", top_features_mrmr)

# ================= 7. Mutual Information Visualization =================
from sklearn.feature_selection import mutual_info_classif
mi_scores = mutual_info_classif(features, target)
mi_series = pd.Series(mi_scores, index=features.columns)
top_features_mi = mi_series.sort_values(ascending=False).head(4)

plt.figure(figsize=(8, 4))
plt.barh(top_features_mi.index, top_features_mi.values, color='salmon')
plt.xlabel("Mutual Information Score")
plt.title("Top 4 Features by Mutual Information")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# ================= 8. تقسیم داده =================
X_train, X_test, y_train, y_test = train_test_split(
    X_selected, target, test_size=0.2, random_state=42, stratify=target
)
X_train = X_train.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

# ================= 9. تعریف مدل‌ها =================
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "SVM": SVC(kernel='rbf', probability=True, random_state=42)
}

# ================= 10. Cross Validation =================
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_results = {name: cross_val_score(model, X_selected, target, cv=kfold, scoring='accuracy')
              for name, model in models.items()}

cv_summary = pd.DataFrame({
    "Model": list(cv_results.keys()),
    "Mean Accuracy": [np.mean(v) for v in cv_results.values()],
    "Std Accuracy": [np.std(v) for v in cv_results.values()],
    "Mean ± Std": [f"{np.mean(v):.4f} ± {np.std(v):.4f}" for v in cv_results.values()]
})
cv_summary.to_excel("CV_Results_Summary_mRMR.xlsx", index=False)
print("\n📊 Cross-Validation Summary:\n", cv_summary)

# ================= 11. تابع امن predict_proba =================
def get_proba_safe(model, X):
    proba = model.predict_proba(X)
    if proba.shape[1] == 1:
        proba = np.hstack([1-proba, proba])
    return proba[:, 1]

# ================= 12. Fusion و Stacked Cross-Validation =================
fusion_cv_scores = []
stacked_cv_scores = []

for train_idx, test_idx in kfold.split(X_selected, target):
    X_train_cv = X_selected.iloc[train_idx].reset_index(drop=True)
    X_test_cv = X_selected.iloc[test_idx].reset_index(drop=True)
    y_train_cv = target.iloc[train_idx].reset_index(drop=True)
    y_test_cv = target.iloc[test_idx].reset_index(drop=True)
    
    # آموزش Base Models
    fitted_models = {}
    for name, model in models.items():
        mdl = clone(model)
        mdl.fit(X_train_cv, y_train_cv)
        fitted_models[name] = mdl
    
    # Two-Level Fusion
    base_preds_train = [get_proba_safe(mdl, X_train_cv) for mdl in fitted_models.values()]
    base_preds_test = [get_proba_safe(mdl, X_test_cv) for mdl in fitted_models.values()]
    
    X_meta_train = pd.DataFrame(np.array(base_preds_train).T, columns=[f"{name}_prob" for name in fitted_models.keys()])
    X_meta_test  = pd.DataFrame(np.array(base_preds_test).T, columns=[f"{name}_prob" for name in fitted_models.keys()])
    
    fusion_model = RandomForestClassifier(n_estimators=300, random_state=42)
    fusion_model.fit(X_meta_train, y_train_cv)
    y_pred_fusion = fusion_model.predict(X_meta_test)
    fusion_cv_scores.append(accuracy_score(y_test_cv, y_pred_fusion))
    
    # Stacked Ensemble
    stacked_model = StackingClassifier(
        estimators=[(name, clone(model)) for name, model in models.items()],
        final_estimator=RandomForestClassifier(n_estimators=300, random_state=42),
        passthrough=True, cv=5, n_jobs=-1
    )
    stacked_model.fit(X_train_cv, y_train_cv)
    y_pred_stacked = stacked_model.predict(X_test_cv)
    stacked_cv_scores.append(accuracy_score(y_test_cv, y_pred_stacked))

cv_results["Two-Level Fusion (RF)"] = np.array(fusion_cv_scores)
cv_results["Stacked Ensemble (RF)"] = np.array(stacked_cv_scores)

cv_summary = pd.DataFrame({
    "Model": list(cv_results.keys()),
    "Mean Accuracy": [np.mean(v) for v in cv_results.values()],
    "Std Accuracy": [np.std(v) for v in cv_results.values()],
    "Mean ± Std": [f"{np.mean(v):.4f} ± {np.std(v):.4f}" for v in cv_results.values()]
})
cv_summary.to_excel("CV_Results_Summary_Full_mRMR.xlsx", index=False)
print("\n📊 Updated CV Summary (Fusion & Stacked):\n", cv_summary)

# ================= 13. آموزش مدل‌ها و ذخیره نتایج =================
confusion_matrices_dict = {}
metrics_summary = []

# Base Models
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    confusion_matrices_dict[name] = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    metrics_summary.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": report['1']['precision'],
        "Recall": report['1']['recall'],
        "F1-score": report['1']['f1-score']
    })

# Fusion
base_preds_train = [get_proba_safe(mdl, X_train) for mdl in models.values()]
base_preds_test = [get_proba_safe(mdl, X_test) for mdl in models.values()]
X_meta_train = pd.DataFrame(np.array(base_preds_train).T, columns=[f"{name}_prob" for name in models.keys()])
X_meta_test  = pd.DataFrame(np.array(base_preds_test).T, columns=[f"{name}_prob" for name in models.keys()])

meta_model_fusion = RandomForestClassifier(n_estimators=300, random_state=42)
meta_model_fusion.fit(X_meta_train, y_train)
y_fusion_pred = meta_model_fusion.predict(X_meta_test)
confusion_matrices_dict["Two-Level Fusion (RF)"] = confusion_matrix(y_test, y_fusion_pred)
report = classification_report(y_test, y_fusion_pred, output_dict=True)
metrics_summary.append({
    "Model": "Two-Level Fusion (RF)",
    "Accuracy": accuracy_score(y_test, y_fusion_pred),
    "Precision": report['1']['precision'],
    "Recall": report['1']['recall'],
    "F1-score": report['1']['f1-score']
})

# Stacked Ensemble
stacked = StackingClassifier(
    estimators=[(name, model) for name, model in models.items()],
    final_estimator=RandomForestClassifier(n_estimators=300, random_state=42),
    passthrough=True, cv=5, n_jobs=-1
)
stacked.fit(X_train, y_train)
y_stacked_pred = stacked.predict(X_test)
confusion_matrices_dict["Stacked Ensemble (RF)"] = confusion_matrix(y_test, y_stacked_pred)
report = classification_report(y_test, y_stacked_pred, output_dict=True)
metrics_summary.append({
    "Model": "Stacked Ensemble (RF)",
    "Accuracy": accuracy_score(y_test, y_stacked_pred),
    "Precision": report['1']['precision'],
    "Recall": report['1']['recall'],
    "F1-score": report['1']['f1-score']
})

# ذخیره نتایج
with pd.ExcelWriter("All_Confusion_Matrices_mRMR.xlsx") as writer:
    for name, cm in confusion_matrices_dict.items():
        pd.DataFrame(cm, index=["Class 0", "Class 1"], columns=["Class 0", "Class 1"]).to_excel(writer, sheet_name=name[:31])

results_df = pd.DataFrame(metrics_summary)
results_df.to_excel("model_metrics_mRMR.xlsx", index=False)

print("\n✅ کد آماده اجرا و بدون خطای inconsistent samples است.")
# ================= 14. ROC Curves =================
plt.figure(figsize=(8,6))
for name, model in models.items():
    model.fit(X_train, y_train)
    y_score = get_proba_safe(model, X_test)
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2.5, label=f"{name} (AUC={roc_auc:.2f})")

# Fusion & Stacked
fusion_models = [("Two-Level Fusion (RF)", get_proba_safe(meta_model_fusion, X_meta_test)),
                 ("Stacked Ensemble (RF)", get_proba_safe(stacked, X_test))]

for name, y_score in fusion_models:
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2.5, label=f"{name} (AUC={roc_auc:.2f})")

plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.5)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves for Classifiers (mRMR Features)")
plt.legend(loc="lower right", fontsize=10, frameon=False)
plt.tight_layout()
plt.savefig("Figure_ROC_mRMR.png", dpi=600, bbox_inches="tight")
plt.show()

# ================= 15. Precision-Recall Curves =================
plt.figure(figsize=(8,6))
for name, model in models.items():
    model.fit(X_train, y_train)
    y_score = get_proba_safe(model, X_test)
    precision, recall, _ = precision_recall_curve(y_test, y_score)
    plt.plot(recall, precision, lw=2.5, label=name)

for name, y_score in fusion_models:
    precision, recall, _ = precision_recall_curve(y_test, y_score)
    plt.plot(recall, precision, lw=2.5, label=name)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves (mRMR Features)")
plt.legend(loc="lower left", fontsize=10, frameon=False)
plt.tight_layout()
plt.savefig("Figure_PR_mRMR.png", dpi=600, bbox_inches="tight")
plt.show()

# ================= 16. Radar Chart - Accuracy, Precision, Recall, F1 =================
from math import pi

models_for_radar = ["Random Forest", "XGBoost", "Logistic Regression", "SVM",
                    "Two-Level Fusion (RF)", "Stacked Ensemble (RF)"]

metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
radar_data = results_df.set_index("Model").loc[models_for_radar, metrics]

# نرمال‌سازی
radar_data_norm = (radar_data - radar_data.min()) / (radar_data.max() - radar_data.min())

num_metrics = len(metrics)
angles = [n / float(num_metrics) * 2 * pi for n in range(num_metrics)]
angles += angles[:1]

plt.figure(figsize=(7,7))
ax = plt.subplot(111, polar=True)
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#17becf"]

for idx, model in enumerate(models_for_radar):
    values = radar_data_norm.loc[model].tolist()
    values += values[:1]
    ax.plot(angles, values, linewidth=2, linestyle='solid', label=model, color=colors[idx])
    ax.fill(angles, values, color=colors[idx], alpha=0.15)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics, fontsize=12)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=10)
ax.set_ylim(0, 1)
plt.title("Comparison of Classifiers Across Multiple Metrics", size=14, y=1.08)
plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1), fontsize=9)
plt.tight_layout()
plt.savefig("Radar_MultiMetric_Comparison.png", dpi=600, bbox_inches="tight")
plt.savefig("Radar_MultiMetric_Comparison.pdf", bbox_inches="tight")
plt.show()

# ================= 17. Pairplot =================
sns.pairplot(df, vars=top_features_mrmr[:4], hue="label", corner=True, diag_kind='kde')
plt.suptitle("Pairwise Feature Distribution by Class", y=1.02)
plt.tight_layout()
plt.savefig("Feature_Distribution_Pairplot.png", dpi=600, bbox_inches="tight")
plt.show()

# ================= 18. Feature Correlation =================
plt.figure(figsize=(8,6))
corr = features.corr()
sns.heatmap(corr, cmap="coolwarm", center=0, square=True, annot=True, fmt=".2f")
plt.title("Correlation Matrix of Input Features")
plt.tight_layout()
plt.savefig("Feature_Correlation_Annotated.png", dpi=600, bbox_inches="tight")
plt.show()

# ================= 19. Model Accuracy Barplot =================
plt.figure(figsize=(9,5))
plt.bar(cv_summary["Model"], cv_summary["Mean Accuracy"],
        yerr=cv_summary["Std Accuracy"], capsize=6,
        color=['steelblue']*4 + ['darkorange', 'crimson'],
        alpha=0.85, edgecolor='black')
plt.ylabel("Mean Accuracy (± Std)")
plt.title("Model Performance with Error Bars (Including Fusion & Stacked)")
plt.ylim(0, 1.05)
plt.xticks(rotation=20)
plt.grid(axis='y', linestyle='--', alpha=0.6)
for i, v in enumerate(cv_summary["Mean Accuracy"]):
    plt.text(i, v + 0.02, f"{v:.3f}", ha='center', fontsize=10)
plt.tight_layout()
plt.savefig("All_Models_Accuracy_ErrorBars_Final.png", dpi=600, bbox_inches="tight")
plt.show()

# ================= 20. Model Comparison Table =================
results_df_sorted = results_df.sort_values(by="Accuracy", ascending=False).reset_index(drop=True)
print("\n📌 Comparison of All Models:")
print(results_df_sorted.to_string(index=False))
results_df_sorted.to_excel("Model_Comparison_Summary.xlsx", index=False)
# ================= 14. Pairplot =================
sns.pairplot(df, vars=top_features_mrmr[:4], hue="label", corner=True, diag_kind='kde')
plt.suptitle("Pairwise Feature Distribution by Class", y=1.02)
plt.tight_layout()
plt.savefig("Feature_Distribution_Pairplot.png", dpi=600, bbox_inches="tight")
plt.show()
# ================= 21.Confusion Matrices Comparison =================
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(16, 12))
num_models = len(confusion_matrices_dict)
for idx, (name, cm) in enumerate(confusion_matrices_dict.items()):
    plt.subplot(3, 3, idx + 1)  # 3x3 grid (تعداد مدل‌ها را بر اساس نیاز تغییر دهید)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=["Class 0", "Class 1"], yticklabels=["Class 0", "Class 1"])
    plt.title(name)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("All_Confusion_Matrices_Comparison.png", dpi=600, bbox_inches="tight")
plt.show()
#####################22.Boxplot
# تبدیل cv_results به DataFrame مناسب برای Boxplot
cv_df = pd.DataFrame({
    "Model": np.repeat(list(cv_results.keys()), [len(v) for v in cv_results.values()]),
    "Accuracy": np.concatenate(list(cv_results.values()))
})

plt.figure(figsize=(10, 6))
sns.boxplot(x="Model", y="Accuracy", data=cv_df, palette="Set2")
sns.swarmplot(x="Model", y="Accuracy", data=cv_df, color=".25", size=6)  # نقاط واقعی فولدها

plt.title("Model Accuracy Across 5-Fold CV")
plt.ylabel("Accuracy")
plt.xlabel("Model")
plt.xticks(rotation=25)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("Boxplot_Model_CV_Accuracy.png", dpi=600, bbox_inches="tight")
plt.show()

# ================= A1. Data Summary Table =================
print("\n📊 Data Summary Table:")
data_summary = pd.DataFrame({
    "Class": target.value_counts().index,
    "Count": target.value_counts().values
})
data_summary["Percentage"] = (data_summary["Count"] / len(target) * 100).round(2)
data_summary["Num Features"] = [features.shape[1]] * len(data_summary)
data_summary["Num Samples"] = [features.shape[0]] * len(data_summary)
print(data_summary)
data_summary.to_excel("Data_Summary_Table.xlsx", index=False)

# ================= A2. SMOTE to balance classes =================
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_selected, target)
print(f"\nBefore SMOTE: {np.bincount(target)} | After SMOTE: {np.bincount(y_resampled)}")

# ================= A3. Stronger Cross-Validation (k=10) =================
from sklearn.model_selection import StratifiedKFold, GridSearchCV
kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

cv_results_10 = {name: cross_val_score(model, X_resampled, y_resampled, cv=kfold, scoring='accuracy')
                 for name, model in models.items()}

plt.figure(figsize=(10,6))
cv_df_10 = pd.DataFrame({
    "Model": np.repeat(list(cv_results_10.keys()), [len(v) for v in cv_results_10.values()]),
    "Accuracy": np.concatenate(list(cv_results_10.values()))
})
sns.boxplot(x="Model", y="Accuracy", data=cv_df_10, palette="Set3")
sns.swarmplot(x="Model", y="Accuracy", data=cv_df_10, color=".25", size=5)
plt.title("Model Accuracy Across 10-Fold CV")
plt.ylabel("Accuracy")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("Boxplot_10Fold_CV_Accuracy.png", dpi=600, bbox_inches="tight")
plt.show()

# ================= A4. Hyperparameter Tuning for Random Forest =================
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10]
}
rf_grid = GridSearchCV(RandomForestClassifier(random_state=42),
                       param_grid, cv=kfold, scoring='f1', n_jobs=-1)
rf_grid.fit(X_train, y_train)
print("\n🔍 Best Hyperparameters for RandomForest:", rf_grid.best_params_)

best_rf = rf_grid.best_estimator_
y_train_pred = best_rf.predict(X_train)
y_test_pred = best_rf.predict(X_test)

print("\n📈 Train/Test Performance (to check overfitting):")
print(f"Train Accuracy: {accuracy_score(y_train, y_train_pred):.3f}, "
      f"F1: {classification_report(y_train, y_train_pred, output_dict=True)['1']['f1-score']:.3f}")
print(f"Test Accuracy: {accuracy_score(y_test, y_test_pred):.3f}, "
      f"F1: {classification_report(y_test, y_test_pred, output_dict=True)['1']['f1-score']:.3f}")
# ================= B1. Normality Tests =================
from scipy.stats import shapiro, kstest, norm
print("\n🧪 Normality Tests (Shapiro–Wilk & Kolmogorov–Smirnov):")
for col in features.columns[:5]:  # بررسی چند ویژگی اول برای نمونه
    data_col = features[col].dropna()
    shapiro_p = shapiro(data_col).pvalue
    ks_p = kstest((data_col - data_col.mean()) / data_col.std(), 'norm').pvalue
    print(f"{col:20s} → Shapiro p = {shapiro_p:.4f}, KS p = {ks_p:.4f}")

# ================= B2. ANOVA + Effect Size =================
from scipy.stats import f_oneway
import pingouin as pg  # اگر نصب نیست: pip install pingouin

anova_res = f_oneway(*(features[target == c][top_features_mrmr[0]] for c in np.unique(target)))
p_value = anova_res.pvalue
eta_squared = pg.anova(data=pd.DataFrame({
    "Feature": features[top_features_mrmr[0]],
    "Label": target
}), dv="Feature", between="Label")["np2"][0]

print(f"\n📊 ANOVA result for {top_features_mrmr[0]}:")
print(f"p = {p_value:.4f} | η² = {eta_squared:.4f}")


