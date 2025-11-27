# applications/train_ae.py
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from models.autoencoder import build_autoencoder

# --- Налаштування ---
BASE_DIR = r"C:\Users\ivani\PycharmProjects\Deep Learn Computer Vision Project"
TRAIN_DIR = os.path.join(BASE_DIR, "seg_train")
IMG_SIZE = (160, 160)
BATCH_SIZE = 32

# --- 1. Завантаження даних ---
# Для автоенкодера нам не потрібні мітки класів (y), тільки самі картинки (x)
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.1)

print("⏳ Завантаження даних для автоенкодера...")
train_gen = datagen.flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='input', subset='training', shuffle=True
)
val_gen = datagen.flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='input', subset='validation', shuffle=False
)

# --- 2. Функція додавання шуму ---
def add_noise(images, noise_factor=0.5):
    noisy_imgs = images + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=images.shape)
    noisy_imgs = np.clip(noisy_imgs, 0., 1.) # Обрізаємо значення, щоб були від 0 до 1
    return noisy_imgs

# Генератор, який видає пари (зашумлене, чисте)
def noise_generator(generator):
    while True:
        batch = next(generator)
        # batch[0] це картинки, batch[1] теж картинки (бо class_mode='input')
        clean_images = batch[0]
        noisy_images = add_noise(clean_images)
        yield (noisy_images, clean_images)

# --- 3. Навчання ---
autoencoder = build_autoencoder(input_shape=(160, 160, 3))
autoencoder.compile(optimizer='adam', loss='binary_crossentropy')

print("🚀 Навчання автоенкодера (Denoising)...")
# Вчимо 10 епох (цього вистачить для демонстрації)
autoencoder.fit(
    noise_generator(train_gen),
    steps_per_epoch=len(train_gen),
    epochs=10,
    validation_data=noise_generator(val_gen),
    validation_steps=len(val_gen)
)

# --- 4. Візуалізація результатів ---
print("🎨 Малюємо результати...")

# Беремо один батч для тесту
test_batch = next(val_gen)[0]
noisy_batch = add_noise(test_batch)
reconstructed_batch = autoencoder.predict(noisy_batch)

n = 5 # Скільки картинок показати
plt.figure(figsize=(15, 6))
for i in range(n):
    # Оригінал (шумний)
    ax = plt.subplot(3, n, i + 1)
    plt.imshow(test_batch[i])
    plt.title("Original")
    plt.axis("off")

    # Зашумлене (Вхід)
    ax = plt.subplot(3, n, i + 1 + n)
    plt.imshow(noisy_batch[i])
    plt.title("Noisy Input")
    plt.axis("off")

    # Відновлене (Вихід)
    ax = plt.subplot(3, n, i + 1 + 2 * n)
    plt.imshow(reconstructed_batch[i])
    plt.title("Reconstructed")
    plt.axis("off")

plt.show()

# Зберігаємо модель для звіту
autoencoder.save('../checkpoints/autoencoder_denoising.keras')