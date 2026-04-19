import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

# ---------------------------
# LABELS
# ---------------------------
emotion_dict = {
    0: "Angry", 1: "Disgusted", 2: "Fearful",
    3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"
}

# ---------------------------
# LOAD MODEL (FULL MODEL)
# ---------------------------
model = load_model("expression_model.h5")
print("✔ Model loaded successfully")

# ---------------------------
# LOAD TEST DATA
# ---------------------------
test_gen = ImageDataGenerator(rescale=1./255)

test_data = test_gen.flow_from_directory(
    'data/test',
    target_size=(48, 48),
    batch_size=64,
    color_mode="grayscale",
    class_mode='categorical',
    shuffle=False
)

# ---------------------------
# PREDICTIONS
# ---------------------------
pred = model.predict(test_data)
pred_classes = np.argmax(pred, axis=1)

true_classes = test_data.classes

print("✔ Predictions completed")

# ---------------------------
# CONFUSION MATRIX
# ---------------------------
cm = confusion_matrix(true_classes, pred_classes)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=list(emotion_dict.values())
)

disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.title("Emotion Recognition Confusion Matrix")
plt.show()

# ---------------------------
# CLASSIFICATION REPORT
# ---------------------------
print("\nClassification Report:\n")
print(classification_report(
    true_classes,
    pred_classes,
    target_names=list(emotion_dict.values())
))