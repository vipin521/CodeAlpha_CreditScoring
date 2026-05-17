import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# LOAD DATA
df = pd.read_csv("credit_data.csv")

print("BEFORE ENCODING:")
print(df.head())

# DROP MISSING VALUES
df = df.dropna()

# ENCODE ALL STRING COLUMNS
for col in df.columns:

    # force every value to string first
    df[col] = df[col].astype(str)

    # encode every column except numeric-only columns
    try:
        df[col] = LabelEncoder().fit_transform(df[col])
    except:
        pass

print("\nAFTER ENCODING:")
print(df.head())

# FEATURES & TARGET
X = df.drop("Risk", axis=1)
y = df["Risk"]

# SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# MODEL
model = LogisticRegression(max_iter=1000)

# TRAIN
model.fit(X_train, y_train)

# PREDICT
predictions = model.predict(X_test)

# ACCURACY
accuracy = accuracy_score(y_test, predictions)

print("\nMODEL TRAINED SUCCESSFULLY")
print(f"Accuracy: {accuracy:.4f}")