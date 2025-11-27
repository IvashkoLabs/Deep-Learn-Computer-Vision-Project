import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
from models.custom_cnn import create_baseline_model  # Використовуємо твою модель з етапу 2

# --- Налаштування ---
BASE_DIR = r"C:\Users\ivani\PycharmProjects\Deep Learn Computer Vision Project"
TRAIN_DIR = os.path.join(BASE_DIR, "seg_train")
TEST_DIR = os.path.join(BASE_DIR, "seg_test")
IMG_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 15  # Трохи менше, щоб швидше порівняти

# --- 1. Генератори даних ---

# Варіант А: Без аугментації (тільки рескейл)
basic_datagen = ImageDataGenerator(rescale=1. / 255)

# Варіант Б: З сильною аугментацією
advanced_datagen = ImageDataGenerator(
    rescale=1. / 255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1. / 255)  # Тест завжди без аугментації!


# --- Функція для запуску експерименту ---
def run_experiment(name, train_datagen):
    print(f"\n🚀 Запуск експерименту: {name}")

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
    )
    test_gen = test_datagen.flow_from_directory(
        TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
    )

    model = create_baseline_model(input_shape=(150, 150, 3), num_classes=train_gen.num_classes)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    history = model.fit(
        train_gen,
        validation_data=test_gen,
        epochs=EPOCHS,
        callbacks=[EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)],
        verbose=1
    )
    return history


# --- Запускаємо порівняння ---
hist_basic = run_experiment("Basic (No Aug)", basic_datagen)
hist_adv = run_experiment("Advanced Augmentation", advanced_datagen)

# --- Малюємо графіки ---
plt.figure(figsize=(12, 5))

# Графік Accuracy
plt.subplot(1, 2, 1)
plt.plot(hist_basic.history['val_accuracy'], label='Basic Val Acc', linestyle='--')
plt.plot(hist_adv.history['val_accuracy'], label='Augmented Val Acc', linewidth=2)
plt.title('Validation Accuracy Comparison')
plt.legend()
plt.grid(True)

# Графік Loss
plt.subplot(1, 2, 2)
plt.plot(hist_basic.history['val_loss'], label='Basic Val Loss', linestyle='--')
plt.plot(hist_adv.history['val_loss'], label='Augmented Val Loss', linewidth=2)
plt.title('Validation Loss Comparison')
plt.legend()
plt.grid(True)

plt.show()