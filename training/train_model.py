import os
import matplotlib
import sys
# Додаємо кореневу папку проекту в шляхи, щоб Python бачив папку models
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# Змушуємо графіки відкриватись у вікні (Tkinter)
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from models.custom_cnn import create_baseline_model
# --- 1. Шляхи ---
BASE_DIR = r"C:\Users\ivani\PycharmProjects\Deep Learn Computer Vision Project"
train_dir = r"C:\Users\ivani\PycharmProjects\Deep Learn Computer Vision Project\seg_train"
test_dir = r"C:\Users\ivani\PycharmProjects\Deep Learn Computer Vision Project\seg_test"

# --- 2. Очищення даних (ВИДАЛЕННЯ БИТИХ ФАЙЛІВ) ---
print("🧹 Перевірка та видалення пошкоджених файлів...")


def clean_directory(directory):
    removed = 0
    for root, _, files in os.walk(directory):
        for name in files:
            path = os.path.join(root, name)
            try:
                # Пробуємо відкрити
                with Image.open(path) as img:
                    img.verify()  # Перевіряє цілісність
            except (IOError, SyntaxError, Image.UnidentifiedImageError):
                # Якщо помилка - видаляємо файл
                print(f"🗑️ Видалено битий файл: {name}")
                os.remove(path)
                removed += 1
    return removed


# Запускаємо чистку
print(f"Пошкоджених файлів видалено з train: {clean_directory(train_dir)}")
print(f"Пошкоджених файлів видалено з test: {clean_directory(test_dir)}")

# --- 3. Підготовка даних ---
IMG_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 20

train_datagen = ImageDataGenerator(rescale=1. / 255)
test_datagen = ImageDataGenerator(rescale=1. / 255)

print("⏳ Створення генераторів...")
train_gen = train_datagen.flow_from_directory(
    train_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
)
test_gen = test_datagen.flow_from_directory(
    test_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)

# Визначаємо кількість класів автоматично
num_classes = train_gen.num_classes
class_names = list(train_gen.class_indices.keys())
print(f"📊 Знайдено класів: {num_classes} -> {class_names}")

# --- 4. Модель ---
num_classes = train_gen.num_classes
model = create_baseline_model(input_shape=(150, 150, 3), num_classes=num_classes)

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# --- 5. Навчання ---
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
checkpoint = ModelCheckpoint('baseline_best.keras', monitor='val_accuracy', save_best_only=True)
# --- Callbacks ---
# Створюємо папку checkpoints, якщо немає
if not os.path.exists('../checkpoints'):
    os.makedirs('../checkpoints')

callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
    ModelCheckpoint('../checkpoints/baseline_best.keras', monitor='val_accuracy', save_best_only=True, verbose=1)
]
# --- Навчання ---
print("🚀 Починаємо навчання...")
try:
    history = model.fit(
        train_gen,
        validation_data=test_gen,
        epochs=EPOCHS,
        #callbacks=[early_stop, checkpoint]
        callbacks=callbacks
    )
except Exception as e:
    print(f"❌ Критична помилка під час навчання: {e}")
    exit()


# --- 6. Візуалізація  ---
def visualize_predictions(model, generator, num_samples=5):
    # Беремо один батч зображень
    images, labels = next(generator)
    preds = model.predict(images)
    class_labels = list(generator.class_indices.keys())

    for i in range(num_samples):
        img = images[i]
        true_idx = np.argmax(labels[i])
        pred_idx = np.argmax(preds[i])
        probs = preds[i]

        color = 'green' if true_idx == pred_idx else 'red'

        # Створюємо вікно
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))

        # Ліва частина - картинка
        ax[0].imshow(img)
        ax[0].axis('off')
        ax[0].set_title(f"True: {class_labels[true_idx]}\nPred: {class_labels[pred_idx]}", color=color, fontsize=12)

        # Права частина - графік ймовірностей (стовпчики)
        y_pos = np.arange(len(class_labels))
        ax[1].barh(y_pos, probs, align='center', color='skyblue')
        ax[1].set_yticks(y_pos)
        ax[1].set_yticklabels(class_labels)
        ax[1].invert_yaxis()
        ax[1].set_xlim(0, 1.1)
        ax[1].set_xlabel('Probability')
        ax[1].set_title('Confidence')

        plt.tight_layout()
        plt.show(block=False)  # block=False дозволяє відкрити кілька вікон підряд
        plt.pause(0.1)

    plt.show()  # Тримає вікна відкритими в кінці


print("👁️ Відкриваю результати...")
visualize_predictions(model, test_gen)