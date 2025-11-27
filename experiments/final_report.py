import sys
import os

# Шлях до кореня
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# --- Налаштування ---
BASE_DIR = r"C:\Users\ivani\PycharmProjects\Deep Learn Computer Vision Project"
TEST_DIR = os.path.join(BASE_DIR, "seg_test")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
IMG_SIZE = (150, 150)
BATCH_SIZE = 32

# Список моделей, які ми хочемо порівняти (перевір назви файлів у папці checkpoints!)
model_files = {
    "Baseline CNN": "baseline_best.keras",
    "MobileNetV2": "MobileNetV2_best.keras",
    "VGG16": "VGG16_best.keras"
    # Якщо якоїсь немає, закоментуй рядок
}

# --- Підготовка тестових даних ---
test_datagen = ImageDataGenerator(rescale=1. / 255)
test_gen = test_datagen.flow_from_directory(
    TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', shuffle=False
)

class_names = list(test_gen.class_indices.keys())

# --- Збір статистики ---
results = []
best_model = None
best_acc = 0.0
best_model_name = ""

print(f"\n{'=' * 50}")
print(f"📊 ФІНАЛЬНЕ ПОРІВНЯННЯ МОДЕЛЕЙ")
print(f"{'=' * 50}")

for name, filename in model_files.items():
    path = os.path.join(CHECKPOINT_DIR, filename)

    if not os.path.exists(path):
        print(f"⚠️ Модель {name} не знайдена за адресою {path}. Пропускаємо.")
        continue

    print(f"🔍 Тестуємо {name}...")

    # 1. Завантаження
    try:
        model = load_model(path)
    except Exception as e:
        print(f"❌ Помилка завантаження {name}: {e}")
        continue

    # 2. Оцінка (Evaluate)
    loss, acc = model.evaluate(test_gen, verbose=0)

    # 3. Розмір файлу (в МБ)
    size_mb = os.path.getsize(path) / (1024 * 1024)

    print(f"   ✅ Accuracy: {acc:.2%}, Size: {size_mb:.2f} MB")

    results.append({
        "Model": name,
        "Test Accuracy": f"{acc:.2%}",
        "Test Loss": f"{loss:.4f}",
        "Size (MB)": f"{size_mb:.2f}"
    })

    # Запам'ятовуємо найкращу
    if acc > best_acc:
        best_acc = acc
        best_model = model
        best_model_name = name

# --- Вивід таблиці ---
print(f"\n{'=' * 50}")
print("🏆 ПІДСУМКОВА ТАБЛИЦЯ")
df = pd.DataFrame(results)
print(df)
print(f"{'=' * 50}")

# --- Матриця помилок для НАЙКРАЩОЇ моделі ---
if best_model:
    print(f"\n🎨 Будуємо матрицю помилок для {best_model_name}...")

    # Отримуємо передбачення
    # Важливо: test_gen.reset() щоб почати з початку
    test_gen.reset()
    Y_pred = best_model.predict(test_gen, verbose=1)
    y_pred = np.argmax(Y_pred, axis=1)
    y_true = test_gen.classes

    # Матриця
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix ({best_model_name})')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()

    # Детальний звіт (Precision, Recall, F1-score)
    print("\n📄 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

print("\n🎉 ПРОЕКТ ЗАВЕРШЕНО! Ти готовий до захисту.")