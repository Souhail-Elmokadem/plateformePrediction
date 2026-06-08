import joblib
from PIL import Image

def extract_image_features(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((128, 128))

    pixels = list(img.getdata())

    r = [p[0] for p in pixels]
    g = [p[1] for p in pixels]
    b = [p[2] for p in pixels]

    return [[
        img.width,
        img.height,
        sum(r)/len(r),
        sum(g)/len(g),
        sum(b)/len(b)
    ]]

def predict_image(image_path, model_path):
    model = joblib.load(model_path)

    features = extract_image_features(image_path)

    prediction = model.predict(features)

    return prediction[0]