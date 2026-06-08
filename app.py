import os
from datetime import datetime
import pandas as pd
import joblib
from flask import Flask, render_template, request, redirect, url_for, flash
from database import init_db, get_connection, add_log
from ml_pipeline import analyze_csv, clean_dataset, process_dataset, train_model, extract_image_features, train_image_model
from flask import send_from_directory
from image_model import predict_image






app = Flask(__name__)
app.secret_key = "secret_key"

UPLOAD_FOLDER = "uploads"
MODEL_FOLDER = "models"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"csv", "png", "jpg", "jpeg", "wav", "mp3"}

init_db()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def dashboard():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM datasets")
    total_datasets = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM dataset_versions")
    total_versions = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM files")
    total_files = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM models")
    total_models = cursor.fetchone()[0]

    cursor.execute("SELECT AVG(accuracy) FROM models")
    avg_accuracy = cursor.fetchone()[0] or 0

    cursor.execute("SELECT COUNT(*) FROM audit_logs")
    total_logs = cursor.fetchone()[0]

    cursor.execute("SELECT SUM(file_size) FROM files")
    total_storage = cursor.fetchone()[0] or 0
    total_storage = round(total_storage / 1024, 2)

    cursor.execute("""
        SELECT dataset_versions.version_name, models.accuracy
        FROM models
        JOIN dataset_versions ON models.dataset_version_id = dataset_versions.id
    """)
    model_results = cursor.fetchall()

    cursor.execute("""
        SELECT stage, COUNT(*)
        FROM dataset_versions
        GROUP BY stage
    """)
    stages = cursor.fetchall()

    cursor.execute("""
        SELECT action, details, created_at
        FROM audit_logs
        ORDER BY id DESC
        LIMIT 5
    """)
    last_logs = cursor.fetchall()

    conn.close()

    return render_template(
        "dashboard.html",
        total_datasets=total_datasets,
        total_versions=total_versions,
        total_files=total_files,
        total_models=total_models,
        avg_accuracy=round(avg_accuracy, 2),
        total_logs=total_logs,
        total_storage=total_storage,
        model_results=model_results,
        stages=stages,
        last_logs=last_logs
    )


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        dataset_name = request.form["dataset_name"]
        description = request.form["description"]
        label = request.form.get("label", "")
        file = request.files["file"]

        if file.filename == "":
            flash("Aucun fichier sélectionné.")
            return redirect(url_for("upload"))

        if not allowed_file(file.filename):
            flash("Format non autorisé. Formats acceptés : csv, png, jpg, jpeg, wav, mp3.")
            return redirect(url_for("upload"))

        file_ext = file.filename.rsplit(".", 1)[1].lower()
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        saved_name = f"{timestamp}_{file.filename}"
        file_path = os.path.join(UPLOAD_FOLDER, saved_name)
        file.save(file_path)

        file_size = os.path.getsize(file_path)

        rows_count = 0
        columns_count = 0
        missing_values = 0    
        if file_ext in ["png", "jpg", "jpeg"]:
            features = extract_image_features(file_path)

            image_features_path = os.path.join(UPLOAD_FOLDER, "image_features.csv")

            new_row = pd.DataFrame([{
                "image_path": file_path,
                "width": features["width"],
                "height": features["height"],
                "mean_r": features["mean_r"],
                "mean_g": features["mean_g"],
                "mean_b": features["mean_b"],
                "label": label
            }])

            if os.path.exists(image_features_path):
                old_df = pd.read_csv(image_features_path)
                final_df = pd.concat([old_df, new_row], ignore_index=True)
            else:
                final_df = new_row

            final_df.to_csv(image_features_path, index=False)

        if file_ext == "csv":
            stats = analyze_csv(file_path)
            rows_count = stats["rows"]
            columns_count = stats["columns"]
            missing_values = stats["missing_values"]

        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO datasets (name, description, created_at)
            VALUES (?, ?, ?)
        """, (
            dataset_name,
            description,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

        dataset_id = cursor.lastrowid

        cursor.execute("""
            INSERT INTO dataset_versions
            (dataset_id, version_name, stage, status, rows_count, columns_count, missing_values, file_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            dataset_id,
            "v1.0",
            "RAW",
            "UPLOADED",
            rows_count,
            columns_count,
            missing_values,
            file_path,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

        version_id = cursor.lastrowid

        cursor.execute("""
            INSERT INTO files
            (dataset_version_id, file_name, file_type, file_path, file_size, uploaded_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            version_id,
            file.filename,
            file_ext,
            file_path,
            file_size,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

        conn.commit()
        conn.close()

        add_log("INGESTION", f"Dataset {dataset_name} importé en version RAW v1.0")

        flash("Dataset ajouté avec succès.")
        return redirect(url_for("datasets"))

    return render_template("upload.html")


@app.route("/datasets")
def datasets():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT 
            dataset_versions.id,
            datasets.name,
            datasets.description,
            dataset_versions.version_name,
            dataset_versions.stage,
            dataset_versions.status,
            dataset_versions.rows_count,
            dataset_versions.columns_count,
            dataset_versions.missing_values,
            files.file_name,
            files.file_type
        FROM dataset_versions
        JOIN datasets ON dataset_versions.dataset_id = datasets.id
        LEFT JOIN files ON dataset_versions.id = files.dataset_version_id
        ORDER BY datasets.id DESC, dataset_versions.id ASC
    """)

    data = cursor.fetchall()
    conn.close()

    return render_template("datasets.html", datasets=data)


@app.route("/clean/<int:version_id>")
def clean(version_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT dataset_id, file_path
        FROM dataset_versions
        WHERE id = ?
    """, (version_id,))

    version = cursor.fetchone()

    if not version:
        flash("Version introuvable.")
        return redirect(url_for("datasets"))

    input_path = version["file_path"]

    if not input_path.endswith(".csv"):
        flash("Le nettoyage est disponible uniquement pour les fichiers CSV.")
        return redirect(url_for("datasets"))

    output_path = input_path.replace(".csv", "_cleaned.csv")

    stats = clean_dataset(input_path, output_path)

    cursor.execute("""
        INSERT INTO dataset_versions
        (dataset_id, version_name, stage, status, rows_count, columns_count, missing_values, file_path, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        version["dataset_id"],
        "v1.1",
        "CLEANED",
        "CLEANED",
        stats["rows"],
        stats["columns"],
        stats["missing_values"],
        output_path,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()

    add_log("CLEANING", f"Version {version_id} nettoyée et transformée en v1.1 CLEANED")

    flash("Dataset nettoyé avec succès.")
    return redirect(url_for("datasets"))


@app.route("/process/<int:version_id>")
def process(version_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT dataset_id, file_path
        FROM dataset_versions
        WHERE id = ?
    """, (version_id,))

    version = cursor.fetchone()

    if not version:
        flash("Version introuvable.")
        return redirect(url_for("datasets"))

    input_path = version["file_path"]
    output_path = input_path.replace(".csv", "_processed.csv")

    stats = process_dataset(input_path, output_path)

    cursor.execute("""
        INSERT INTO dataset_versions
        (dataset_id, version_name, stage, status, rows_count, columns_count, missing_values, file_path, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        version["dataset_id"],
        "v1.2",
        "PROCESSED",
        "READY_FOR_TRAINING",
        stats["rows"],
        stats["columns"],
        stats["missing_values"],
        output_path,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()

    add_log("PROCESSING", f"Version {version_id} transformée en v1.2 PROCESSED")

    flash("Dataset préparé pour l'entraînement.")
    return redirect(url_for("datasets"))


@app.route("/train/<int:version_id>")
def train(version_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT file_path, stage
        FROM dataset_versions
        WHERE id = ?
    """, (version_id,))

    version = cursor.fetchone()

    if not version:
        flash("Version introuvable.")
        return redirect(url_for("datasets"))

    if version["stage"] != "PROCESSED":
        flash("Il faut d'abord passer par CLEANED puis PROCESSED avant l'entraînement.")
        return redirect(url_for("datasets"))

    model_path = os.path.join(MODEL_FOLDER, f"model_version_{version_id}.pkl")

    try:
        accuracy = train_model(version["file_path"], model_path)

        cursor.execute("""
            INSERT INTO models
            (dataset_version_id, algorithm, accuracy, model_path, trained_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            version_id,
            "Random Forest",
            accuracy,
            model_path,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

        cursor.execute("""
            UPDATE dataset_versions
            SET stage = ?, status = ?
            WHERE id = ?
        """, (
            "TRAINING",
            "TRAINED",
            version_id
        ))

        conn.commit()

        add_log("TRAINING", f"Modèle Random Forest entraîné sur la version {version_id}")

        flash(f"Modèle entraîné avec succès. Accuracy : {round(accuracy, 2)}")

    except Exception as e:
        flash(f"Erreur pendant l'entraînement : {str(e)}")

    conn.close()
    return redirect(url_for("models_page"))


@app.route("/models")
def models_page():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT 
            models.id,
            datasets.name,
            dataset_versions.version_name,
            dataset_versions.stage,
            models.algorithm,
            models.accuracy,
            models.trained_at
        FROM models
        JOIN dataset_versions ON models.dataset_version_id = dataset_versions.id
        JOIN datasets ON dataset_versions.dataset_id = datasets.id
        ORDER BY models.id DESC
    """)

    models_data = cursor.fetchall()
    conn.close()

    return render_template("models.html", models=models_data)


@app.route("/audit")
def audit():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT action, details, created_at
        FROM audit_logs
        ORDER BY id DESC
    """)

    logs = cursor.fetchall()
    conn.close()

    return render_template("audit.html", logs=logs)
@app.route("/train-images")
def train_images():
    image_features_path = os.path.join(UPLOAD_FOLDER, "image_features.csv")

    if not os.path.exists(image_features_path):
        flash("Aucune image disponible pour l'entraînement.")
        return redirect(url_for("datasets"))

    model_path = os.path.join(MODEL_FOLDER, "image_classifier.pkl")

    try:
        accuracy = train_image_model(image_features_path, model_path)

        add_log("IMAGE TRAINING", "Modèle de classification d'images entraîné")

        flash(f"Modèle image entraîné avec succès. Accuracy : {round(accuracy, 2)}")

    except Exception as e:
        flash(f"Erreur entraînement image : {str(e)}")

    return redirect(url_for("dashboard"))
@app.route("/predict-image", methods=["GET", "POST"])
def predict_image_page():
    prediction = None
    confidence = None
    image_name = None

    if request.method == "POST":
        file = request.files["file"]

        if file.filename == "":
            flash("Aucune image sélectionnée.")
            return redirect(url_for("predict_image_page"))

        file_ext = file.filename.rsplit(".", 1)[1].lower()

        if file_ext not in ["png", "jpg", "jpeg"]:
            flash("Merci d'uploader une image PNG, JPG ou JPEG.")
            return redirect(url_for("predict_image_page"))

        test_name = "test_" + file.filename
        test_path = os.path.join(UPLOAD_FOLDER, test_name)
        file.save(test_path)

        from image_model import predict_image

        results = predict_image(test_path)

        prediction = results[0][1]
        confidence = round(results[0][2] * 100, 2)
        image_name = test_name

        add_log("IMAGE PREDICTION", f"Image {file.filename} prédite comme {prediction}")

    return render_template(
        "predict_image.html",
        prediction=prediction,
        confidence=confidence,
        image_name=image_name
    )
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


if __name__ == "__main__":
    app.run(debug=True)