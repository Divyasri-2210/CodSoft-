import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
df = pd.read_csv("C:\\Users\\divya\\OneDrive\\Documents\\CodeSoft\\movie_ratings.csv", encoding="latin1")
print("First 5 rows of dataset:")
print(df.head(), "\n")
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna("Unknown")
    else:
        df[col] = df[col].fillna(df[col].median())
features = ["Genre", "Director", "Actor 1", "Actor 2", "Actor 3"]
target = "Rating"
df_encoded = pd.get_dummies(df[features], drop_first=True)
X = df_encoded
y = df[target]
X = X[y.notnull()]
y = y[y.notnull()]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("R² Score:", r2_score(y_test, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
