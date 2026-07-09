import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
)
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
import category_encoders as ce
from sklearn.neighbors import KNeighborsRegressor
from sklearn.impute import SimpleImputer
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from catboost import CatBoostRegressor


# Налаштування відображення
pd.set_option('display.max_columns', None)
sns.set(style="whitegrid", font_scale=1.1)

# -----------------------------
# 1. Завантаження та перевірка датасету
# -----------------------------

with open('../datasets/mod_05_topic_10_various_data.pkl', 'rb') as fl:
    datasets = pickle.load(fl)

autos = datasets['autos']
autos['stroke_ratio'] = autos['stroke'] / autos['bore']
autos[['stroke', 'bore', 'stroke_ratio']].head()

