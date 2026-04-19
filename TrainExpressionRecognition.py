import cv2
import warnings
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Flatten
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

warnings.filterwarnings("ignore")

# -----------------------------
# DATA PREPROCESSING
# -----------------------------
train_gen = ImageDataGenerator(rescale=1./255)
val_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    'data/train',
    target_size=(48, 48),
    batch_size=64,
    color_mode="grayscale",
    class_mode='categorical'
)

val_data = val_gen.flow_from_directory(
    'data/test',
    target_size=(48, 48),
    batch_size=64,
    color_mode="grayscale",
    class_mode='categorical'
)

# -----------------------------
# MODEL
# -----------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Dropout(0.25),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Dropout(0.25),

    Flatten(),
    Dense(1024, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')
])

# -----------------------------
# COMPILE
# -----------------------------
model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=0.0001), 
    metrics=['accuracy']
)

# -----------------------------
# TRAIN
# -----------------------------
model.fit(
    train_data,
    steps_per_epoch=train_data.samples // 64,
    epochs=30,
    validation_data=val_data,
    validation_steps=val_data.samples // 64
)

# -----------------------------
# SAVE MODEL (BEST METHOD)
# -----------------------------
model.save("expression_model.h5")

print("✔ Model training completed and saved!")