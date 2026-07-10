import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.preprocessing import OrdinalEncoder
from sklearn.feature_selection import mutual_info_regression

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.ensemble import RandomForestRegressor

import category_encoders as ce


# Налаштування відображення
pd.set_option('display.max_columns', None)
sns.set(style="whitegrid", font_scale=1.1)

# -----------------------------
# 1. Завантаження та перевірка датасету
# -----------------------------

# 1.1. Autos dataset
TRAIN_DATA_PATH = Path("data/raw/mod_05_topic_10_various_data.pkl")

with open(TRAIN_DATA_PATH, 'rb') as fl:
    datasets = pickle.load(fl)

autos = datasets['autos']
autos["stroke_ratio"] = autos["stroke"] / autos["bore"]
autos[["stroke", "bore", "stroke_ratio"]].head()

#train_df = pd.read_csv(TRAIN_DATA_PATH, header=1, encoding="latin1")

print("\nTRAIN SHAPE:", autos.shape)

print("\n=== TRAIN INFO ===")
autos.info()

print("\n=== TRAIN DESCRIBE (NUMERIC) ===")
print(autos.select_dtypes(include=["number"]).describe().T)

print("\n=== TRAIN DESCRIBE (OBJECT) ===")
print(autos.select_dtypes(include=["object", "string"]).describe().T)

duplicated = autos.duplicated().sum()
print(f"\n=== DUPLICATED ROWS ===\nTotal duplicated rows: {duplicated}")

# 1.2. Базовий EDA для регресійної задачі (ціль: price)
TARGET_COL = "price"

# 1.2.1. Перевірка базових статистик цільової змінної
print("\n=== TARGET DISTRIBUTION (price) ===")
print(autos[TARGET_COL].describe())

plt.figure(figsize=(8, 5))
sns.histplot(autos[TARGET_COL], kde=True, bins=30)
plt.title("Розподіл цільової змінної: price")
plt.xlabel("price")
plt.ylabel("count")
plt.tight_layout()
plt.show()

# 1.2.2. Розподіли основних числових ознак
num_cols = autos.select_dtypes(include=["number"]).columns.tolist()

autos[num_cols].hist(bins=25, figsize=(14, 10))
plt.suptitle("Розподіли числових ознак", y=0.95)
plt.tight_layout()
plt.show()

# 1.2.3. Кореляційна матриця для числових ознак
corr_matrix = autos[num_cols].corr()

print("\n=== CORRELATION MATRIX (NUMERIC FEATURES) ===")
print(corr_matrix[TARGET_COL].sort_values(ascending=False))

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=False, cmap="coolwarm", center=0)
plt.title("Кореляційна матриця числових ознак")
plt.tight_layout()
plt.show()

# 1.2.4. Взаємозв'язок ключових ознак із price (scatterplots)
key_num_features = [
    "engine_size",
    "horsepower",
    "curb_weight",
    "city_mpg",
    "highway_mpg",
    "wheel_base",
    "length",
    "width",
    "stroke_ratio",
    ]

for col in key_num_features:
    print(f"\nChecking column: {col}")

    if col not in autos.columns:
        print(f"\n⚠ Column '{col}' not found — skipping")
        continue

    # Перевірка на константність
    if autos[col].nunique() < 2:
        print(f"\n⚠ Column '{col}' has only one unique value — skipping")
        continue

    # Перевірка на NaN
    if autos[col].isna().sum() > 0:
        print(f"⚠ Column '{col}' contains NaN values — skipping")
        continue

    # Малюємо графік
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=autos, x=col, y=TARGET_COL)
    plt.title(f"\nЗв'язок між {col} та {TARGET_COL}")
    plt.tight_layout()
    plt.show()


# 1.2.5. Аналіз категоріальних ознак: кількість категорій та частоти
cat_cols = autos.select_dtypes(include=["object"]).columns.tolist()

print("\n=== CATEGORICAL FEATURES OVERVIEW ===")
for col in cat_cols:
    print(f"\n[{col}] - n_unique: {autos[col].nunique()}")
    print(autos[col].value_counts().head(10))

# 1.2.6. Вплив категоріальних ознак на середню ціну (групування)
for col in cat_cols:
    plt.figure(figsize=(10, 4))
    avg_price = autos.groupby(col)[TARGET_COL].mean().sort_values(ascending=False)
    sns.barplot(x=avg_price.index, y=avg_price.values)
    plt.title(f"Середня ціна за категорією: {col}")
    plt.xlabel(col)
    plt.ylabel(f"mean({TARGET_COL})")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# 1.2.7. Pairplot для підмножини ознак (щоб не перевантажувати)
pairplot_cols = ["price", "engine_size", "horsepower", "curb_weight", "city_mpg", "highway_mpg"]

existing_pairplot_cols = [c for c in pairplot_cols if c in autos.columns]

sns.pairplot(autos[existing_pairplot_cols], diag_kind="kde")
plt.suptitle("Pairplot ключових числових ознак", y=1.02)
plt.show()


# ============================================================
# 2. Визначення дискретних ознак (у широкому розумінні)
# ============================================================

# 2.1Категоріальні ознаки (тип object)
cat_cols = autos.select_dtypes(include=["object"]).columns.tolist()

# 2.2. Числові ознаки з малим числом унікальних значень (< 15)
disc_num_cols = [
    col for col in autos.select_dtypes(include=["number"]).columns
    if autos[col].nunique() < 15 and col != "compression_ratio" # бо compression_ratio не виглядає дискретною ознакою
    ]

# 2.3. Об’єднаний список дискретних ознак
discrete_features = cat_cols + disc_num_cols

print("\n=== DISCRETE FEATURES ===")
print(discrete_features)


# ============================================================
# 3. Розрахунок Mutual Information між ознаками та price
# ============================================================

# 3.1. Копія датасету для MI
df_mi = autos.copy()

# 3.2. Кодування категоріальних ознак (OrdinalEncoder — оптимальний для MI)
encoder = OrdinalEncoder()
df_mi[cat_cols] = encoder.fit_transform(df_mi[cat_cols])

# 3.3. Формування X та y
X = df_mi.drop(columns=["price"])
y = df_mi["price"]

# 3.4. Булевий масив для позначення дискретних ознак
discrete_mask = [col in discrete_features for col in X.columns]

# 3.5. Розрахунок MI
mi_scores = mutual_info_regression(X, y, discrete_features=discrete_mask, random_state=42)

# 3.6. Формування таблиці результатів
mi_series = pd.Series(mi_scores, index=X.columns).sort_values(ascending=False)

print("\n=== MUTUAL INFORMATION SCORES ===")
print(mi_series)


# ============================================================
# 4. Оцінювання важливості ознак через RandomForestRegressor
# ============================================================

# 4.1. Визначення ознак
# Категоріальні ознаки (ми вже визначали їх у кроці 2)
cat_cols = autos.select_dtypes(include=["object"]).columns.tolist()

# Числові ознаки
num_cols = autos.select_dtypes(include=["number"]).columns.tolist()
num_cols.remove("price")  # цільова змінна не входить у X

# 4.2. Побудова трансформера для кодування категорій
# проведемо кодування категоріальних / дискретних ознак коректно
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols)
    ]
)

# 4.3. Побудова моделі RandomForestRegressor
rf_model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ))
])

# 4.4. Формування X та y
X = autos.drop(columns=["price"])
y = autos["price"]

# 4.5. Навчання моделі
rf_model.fit(X, y)

# 4.6. Отримання важливості ознак
# Важливо: після OneHotEncoder кількість ознак збільшується.
# Тому треба отримати правильні імена колонок.

# Імена ознак після трансформації
encoded_cat_cols = rf_model.named_steps["preprocess"] \
    .named_transformers_["cat"] \
    .get_feature_names_out(cat_cols)

all_feature_names = list(encoded_cat_cols) + num_cols

# Важливості ознак
importances = rf_model.named_steps["model"].feature_importances_

# Створення Series для зручності
fi_series = pd.Series(importances, index=all_feature_names) \
    .sort_values(ascending=True)

print("\n=== FEATURE IMPORTANCE (RandomForestRegressor) ===")
print(fi_series)

# 4.7. Візуалізація важливості ознак
plt.figure(figsize=(10, 14))
fi_series.plot.barh()
plt.title("Важливість ознак (RandomForestRegressor)")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()


# ============================================================
# 5. Масштабування MI та FI + Агрегування FI до оригінальних ознак
# ============================================================

# df_compare буде містити MI та FI по ОДНИХ І ТИХ САМИХ ознаках
# MI — вже по оригінальних ознаках
# FI — треба агрегувати з dummy назад до оригінальних ознак

fi_full = fi_series.copy()   # FI після OneHotEncoder

agg_fi = {}

# 5.1. Числові ознаки — беремо як є
for col in num_cols:
    agg_fi[col] = fi_full.get(col, 0.0)

# 5.2. Категоріальні ознаки — сумуємо всі dummy-колонки
for cat in cat_cols:
    mask = fi_full.index.str.startswith(cat + "_")
    agg_fi[cat] = fi_full[mask].sum()

fi_agg_series = pd.Series(agg_fi).sort_values(ascending=False)

print("\n=== AGGREGATED FEATURE IMPORTANCE (ORIGINAL FEATURES) ===")
print(fi_agg_series)


# 5.3. Об’єднання MI та FI в один DataFrame
df_compare = pd.DataFrame({
    "MI": mi_series,
    "FI": fi_agg_series
})

# Викидаємо ознаки, для яких немає MI або FI
df_compare = df_compare.dropna()

# Ранжування (0–1)
df_compare["MI_rank"] = df_compare["MI"].rank(pct=True)
df_compare["FI_rank"] = df_compare["FI"].rank(pct=True)

# Сортуємо за MI_rank (можна за FI_rank — не принципово)
df_compare_sorted = df_compare.sort_values("MI_rank", ascending=False)

print("\n=== COMPARISON (MI vs FI, RANKED) ===")
print(df_compare_sorted)


# ============================================================
# 6. Побудова grouped barplot через seaborn.catplot()
# ============================================================

# Переформатування через melt()
df_melt = df_compare_sorted[["MI_rank", "FI_rank"]].reset_index().melt(
    id_vars="index",
    value_vars=["MI_rank", "FI_rank"],
    var_name="metric",
    value_name="value"
)

df_melt.rename(columns={"index": "feature"}, inplace=True)

import seaborn as sns

# ВАЖЛИВО: НЕ створюємо plt.figure(), бо catplot сам створює фігуру
g = sns.catplot(
    data=df_melt,
    kind="bar",
    x="value",
    y="feature",
    hue="metric",
    height=14,
    aspect=1.2,
    palette="Set2"
)

g.set_axis_labels("Rank (0–1)", "Feature")
g.fig.suptitle("Порівняння MI та Feature Importance (ранги 0–1)", y=1.02)

plt.show()