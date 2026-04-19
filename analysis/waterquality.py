#%% Pakete importieren
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn import svm
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.svm import LinearSVC
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.dummy import DummyClassifier

from plotnine import *; ggplot, aes, geom_point, geom_smooth, xlim, geom_bar
from sklearn.metrics import r2_score
from sklearn.metrics import confusion_matrix, auc, accuracy_score, classification_report
import warnings 
warnings.filterwarnings("ignore")

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.model_selection import cross_val_score

#%% Daten einlesen: 

waterq_raw = pd.read_csv("../data/water_potability_raw.csv")
waterq_raw
waterq = waterq_raw.copy()

# %% Data Overview
# 0: Non-Potable, 1: Potable
# 9 columns: ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Potability
print(waterq_raw.shape)
print(waterq_raw.columns)
print(waterq_raw.info())

#%% Check missing data
print(waterq_raw.isna().sum())
print(waterq_raw.duplicated().sum())

#%% statistic
#waterq_raw.describe()

#%% Handle missing data
waterq["ph"] = waterq["ph"].fillna(waterq["ph"].median())
waterq["Sulfate"] = waterq["Sulfate"].fillna(waterq["Sulfate"].median())
waterq["Trihalomethanes"] = waterq["Trihalomethanes"].fillna(waterq["Trihalomethanes"].median())

print(waterq.isna().sum())

#%% Min & Max
waterq.describe().loc[["min","max"]].T


#%% Distribution
cols = waterq.columns.drop("Potability")
waterq_long = waterq.melt(
    value_vars=cols,
    var_name="Parameter",
    value_name="Value"
)
p =(
    ggplot(waterq_long, aes(x="Value"))
    + geom_histogram(bins=30, fill="lightblue", color="black")
    + facet_wrap("~Parameter", scales="free")
    + labs(title="Distribution of All Parameters")
)
display(p)
p.save("../reports/distribution_all_parameters.png")

#%% Upper & Lower Limit
result = []

for col in cols:
    q1 = waterq[col].quantile(0.25)
    q3 = waterq[col].quantile(0.75)
    iqr = q3 - q1
    
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    lower = max(lower,0)
    result.append([col, round(lower, 2), round(upper, 2)])

import pandas as pd
pd.DataFrame(result, columns=["Parameter", "Lower", "Upper"])

# %% Correlation heatmap

corr = waterq.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))

plt.figure(figsize=(10,8))
sns.heatmap(
    corr,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5
)
plt.title("Correlation Heatmap")
plt.savefig("../reports/correlation_heatmap.png")
plt.show()
print(corr["Potability"].sort_values(ascending=False))

# %% Scatter Outlier
plt.figure(figsize=(15,10))
for i, col in enumerate(cols):
    plt.subplot(3, 3, i+1)
    plt.scatter(range(len(waterq)), waterq[col], 
                color='turquoise', s=10)
    
    # count outlier
    q1 = waterq[col].quantile(0.25)
    q3 = waterq[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    
    # labelling outlier (red)
    outliers = (waterq[col] < lower) | (waterq[col] > upper)
    plt.scatter(
        waterq.index[outliers],
        waterq[col][outliers],
        color='red',
        s=10
    )
    plt.title(col)

    outliers = ((waterq[col] < lower) | (waterq[col] > upper)).sum()
    percent = outliers / len(waterq) * 100
    print(f"{col}: {outliers} outliers ({percent:.1f}%)")

plt.tight_layout()
plt.savefig("../reports/scatter_outliers.png")
plt.show()

#%%
# Target Variable: Potability
# Figure out the percentage of potable and non-potable water in the dataset
potable_counts = waterq["Potability"].value_counts()
print(potable_counts)
print(potable_counts / len(waterq) * 100)

# %% Feature-Target-Split
X = waterq.drop("Potability", axis=1)
y = waterq[["Potability"]]

# %%  Train-Test-Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    shuffle=True, 
    stratify=y,
    random_state=42
)
y_train

#%% Resampling check:
print(np.sum(y_test) / len(y_test))
print(np.sum(y_train) / len(y_train))

#%% Data scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# %% Modell training & evaluation
models_list = [
    LogisticRegression(max_iter=1000, class_weight="balanced"),
    DecisionTreeClassifier(max_depth=5, min_samples_split=10,
    class_weight="balanced", random_state=42), 
    RandomForestClassifier(n_estimators=100, class_weight="balanced"), 
    SVC(C=10, gamma=0.1, class_weight="balanced"), 
    LinearSVC(class_weight="balanced"), 
    GradientBoostingClassifier(random_state=42),
    XGBClassifier()
]
accuracyList =[]

plt.figure(figsize=(15,10))

# each plot for each model
#for model in models_list:
    #model.fit(X_train_scaled, y_train)
    #y_test_pred = model.predict(X_test_scaled)
    #cm = confusion_matrix(y_true=y_test, y_pred=y_test_pred)

    #sns.heatmap(cm, annot=True, fmt=".0f",
        #cbar= False) #fmt=".0f bewirkt: keine Nachkommastellen
    #accuracy = accuracy_score(y_true=y_test, y_pred = y_test_pred)
    #accuracyList.append(accuracy)
    #print(f"{model.__class__.__name__}. Das Modell sagt {accuracy*100}% der Fälle korrekt vorher")
    #y_test['Potability'].value_counts()
    

for i, model in enumerate(models_list):
    model.fit(X_train_scaled, y_train)
    y_test_pred = model.predict(X_test_scaled)

    cm = confusion_matrix(y_test, y_test_pred)

    plt.subplot(3, 3, i + 1)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["0", "1"],
        yticklabels=["0", "1"]
    )

    plt.title(model.__class__.__name__)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    accuracy = accuracy_score(y_test, y_test_pred)
    accuracyList.append(accuracy)
    print(f"{model.__class__.__name__}: {accuracy*100:.2f}%")

plt.tight_layout()
plt.savefig("../reports/model_confusion_matrices.png")
plt.show()

#%% Accuracy comparison
model_names = [model.__class__.__name__ 
               for model in models_list]
my_dict = {
    'models': model_names,
    'accuracy': accuracyList
}
pd.DataFrame(my_dict)

#%% Classification report
for model in models_list:
    model.fit(X_train_scaled, y_train)
    y_test_pred = model.predict(X_test_scaled)

    print(f"\n=== {model.__class__.__name__} ===")
    print(classification_report(y_test, y_test_pred))


# %% Cross Validation: StratifiedKfold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for model in models_list:
    scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="f1")
    
    print(f"\n{model.__class__.__name__}")
    print("F1 per fold:", np.round(scores, 4))
    print("Mean F1:", round(scores.mean(), 4))



