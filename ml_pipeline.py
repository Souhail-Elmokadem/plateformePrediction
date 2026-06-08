import pandas as pd
import joblib
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def analyze_csv(csv_path):
    df = pd.read_csv(csv_path)
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_values": int(df.isnull().sum().sum())
    }


def clean_dataset(input_path, output_path):
    df = pd.read_csv(input_path)
    df = df.drop_duplicates()

    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna("unknown")

    df.to_csv(output_path, index=False)
    return analyze_csv(output_path)


def process_dataset(input_path, output_path):
    df = pd.read_csv(input_path)

    if "customer_id" in df.columns:
        df = df.drop(columns=["customer_id"])

    df = pd.get_dummies(df)
    df.to_csv(output_path, index=False)

    return analyze_csv(output_path)


def train_model(csv_path, model_output_path):
    df = pd.read_csv(csv_path)

    if "target" not in df.columns:
        raise ValueError("Le fichier doit contenir une colonne target.")

    X = df.drop("target", axis=1)
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    joblib.dump(model, model_output_path)
    return accuracy


def extract_image_features(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((128, 128))

    pixels = list(img.getdata())

    r_values = [p[0] for p in pixels]
    g_values = [p[1] for p in pixels]
    b_values = [p[2] for p in pixels]

    features = {
        "width": img.width,
        "height": img.height,
        "mean_r": sum(r_values) / len(r_values),
        "mean_g": sum(g_values) / len(g_values),
        "mean_b": sum(b_values) / len(b_values)
    }

    return features


def train_image_model(image_features_csv, model_output_path):
    df = pd.read_csv(image_features_csv)

    if "label" not in df.columns:
        raise ValueError("Les images doivent avoir un label.")

    if df["label"].nunique() < 2:
        raise ValueError("Il faut au moins 2 labels différents pour entraîner un modèle image.")

    X = df.drop(["label", "image_path"], axis=1)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    joblib.dump(model, model_output_path)

    return accuracy