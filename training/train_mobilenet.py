import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import os

# ===============================
# PATHS
# ===============================
TRAIN_DIR = r"D:\facial emotion\facial_emotion_mnc\data\train"
TEST_DIR  = r"D:\facial emotion\facial_emotion_mnc\data\test"
MODEL_DIR = r"D:\facial emotion\facial_emotion_mnc\model"

os.makedirs(MODEL_DIR, exist_ok=True)

# ===============================
# DATA GENERATORS
# ===============================
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    zoom_range=0.2,
    horizontal_flip=True
)

test_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    TRAIN_DIR,
    target_size=(96, 96),
    color_mode="rgb",     # MobileNet needs RGB
    batch_size=32,
    class_mode="categorical"
)

test_data = test_gen.flow_from_directory(
    TEST_DIR,
    target_size=(96, 96),
    color_mode="rgb",
    batch_size=32,
    class_mode="categorical"
)

print("\nCLASSES FOUND:")
print(train_data.class_indices)

# ===============================
# BASE MODEL (PRETRAINED)
# ===============================
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(96, 96, 3)
)

base_model.trainable = False  # IMPORTANT

# ===============================
# CUSTOM HEAD
# ===============================
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)

output = Dense(7, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

# ===============================
# COMPILE
# ===============================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ===============================
# CALLBACKS
# ===============================
callbacks = [
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=3,
        verbose=1
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True
    )
]

# ===============================
# TRAIN
# ===============================
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=40,
    callbacks=callbacks
)

# ===============================
# SAVE MODEL
# ===============================
model.save(os.path.join(MODEL_DIR, "emotion_mobilenet.h5"))
print("\n MOBILE NET MODEL SAVED SUCCESSFULLY")
