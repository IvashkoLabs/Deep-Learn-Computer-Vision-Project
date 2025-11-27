import sys
import os

# Додаємо шлях до кореневої папки
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from models.transfer_models import build_transfer_model  # Імпорт нашої функції

# --- Налаштування ---
BASE_DIR = r"C:\Users\ivani\PycharmProjects\Deep Learn Computer Vision Project"
TRAIN_DIR = os.path.join(BASE_DIR, "seg_train")
TEST_DIR = os.path.join(BASE_DIR, "seg_test")
IMG_SIZE = (150, 150)  # Розмір можна збільшити до 224x224 для кращої точності
BATCH_SIZE = 32
EPOCHS = 10

# Моделі для порівняння (Згідно завдання мінімум 2)
MODELS_TO_COMPARE = ['VGG16', 'MobileNetV2']

# --- Дані ---
print("📊 Підготовка даних...")
train_datagen = ImageDataGenerator(rescale=1. / 255)
test_datagen = ImageDataGenerator(rescale=1. / 255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
)
test_gen = test_datagen.flow_from_directory(
    TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)

num_classes = train_gen.num_classes

# --- Цикл порівняння моделей ---
history_dict = {}

for model_name in MODELS_TO_COMPARE:
    print(f"\n{'=' * 40}")
    print(f"🚀 Тренування моделі: {model_name} (Feature Extraction)")
    print(f"{'=' * 40}")

    # 1. Будуємо модель
    model, base_model = build_transfer_model(model_name, input_shape=(150, 150, 3), num_classes=num_classes)

    # 2. Компілюємо
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # 3. Callbacks
    checkpoint_path = f"../checkpoints/{model_name}_best.keras"
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
        ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True)
    ]

    # 4. Тренуємо
    history = model.fit(
        train_gen,
        validation_data=test_gen,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Зберігаємо історію для графіків
    history_dict[model_name] = history.history['val_accuracy']

    # --- Fine-Tuning (Додаткове завдання етапу 3) ---
    print(f"🔓 Розморожування та Fine-Tuning для {model_name}...")
    base_model.trainable = True  # Розморожуємо всі шари

    # Важливо: Дуже малий Learning Rate для Fine-Tuning
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss='categorical_crossentropy', metrics=['accuracy'])

    # Довчаємо ще трохи (5 епох)
    model.fit(train_gen, validation_data=test_gen, epochs=5, callbacks=callbacks)

# --- Порівняння результатів ---
plt.figure(figsize=(10, 6))
for name, val_acc in history_dict.items():
    plt.plot(val_acc, label=f'{name} Val Accuracy')

plt.title('Порівняння моделей (Transfer Learning)')
plt.xlabel('Epochs')
plt.ylabel('Validation Accuracy')
plt.legend()
plt.grid(True)
plt.show()

print("\n✅ Етап 3 завершено! Моделі збережено в папці checkpoints/")