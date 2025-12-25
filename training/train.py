import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os

# Parameter
img_size = 224
batch_size = 32
dataset_dir = "training/dataset"

# Data Augmentasi
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    os.path.join(dataset_dir, 'train'),
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    os.path.join(dataset_dir, 'val'),
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical'
)

# MobileNetV3Small Model
base_model = MobileNetV3Small(input_shape=(img_size, img_size, 3),
                              include_top=False,
                              weights='imagenet',
                              include_preprocessing=False)  # jangan lupa flag ini jika error

base_model.trainable = False  # freeze layer awal

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(train_generator.num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=50
)

# Konversi ke TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Simpan model TFLite
with open('mobilenetv3_batik.tflite', 'wb') as f:
    f.write(tflite_model)

print("Model disimpan ke mobilenetv3_batik.tflite")

# Plot
plt.plot(history.history['accuracy'], label='Akurasi Train')
plt.plot(history.history['val_accuracy'], label='Akurasi Validasi')
plt.title("Akurasi Model Batik (MobileNetV3)")
plt.xlabel("Epoch")
plt.ylabel("Akurasi")
plt.legend()
plt.grid()
plt.show()

