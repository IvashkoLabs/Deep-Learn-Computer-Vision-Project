import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# --- Шляхи до папок ---
train_dir = r"C:\Users\ivani\PycharmProjects\Deep Learn Computer Vision Project\seg_train"
test_dir = r"C:\Users\ivani\PycharmProjects\Deep Learn Computer Vision Project\seg_test"
IMG_SIZE = (150, 150) # Рекомендований розмір
BATCH_SIZE = 32

print("🧭 Перевірка шляхів:")
print("Train exists:", os.path.exists(train_dir))
print("Test exists:", os.path.exists(test_dir))
if not os.path.exists(train_dir) or not os.path.exists(test_dir):
    raise FileNotFoundError("❌ Перевір шляхи train_dir та test_dir!")

# --- Перевірка пошкоджених файлів ---
def check_images(directory):
    bad_files = []
    for root, _, files in os.walk(directory):
        for name in files:
            path = os.path.join(root, name)
            try:
                with Image.open(path) as img:
                    img.verify()
            except Exception:
                bad_files.append(path)
    return bad_files

bad_train = check_images(train_dir)
bad_test = check_images(test_dir)
print("❌ Пошкоджені файли у train:", len(bad_train))
print("❌ Пошкоджені файли у test:", len(bad_test))

# --- Генератори зображень ---
train_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)
test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# --- Модель CNN ---
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(6, activation='softmax') # 6 класів, softmax для ймовірностей     Dense(train_gen.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
print("✅ Модель скомпільовано.")
# --- 3. Callbacks (Early Stopping + Best Model) ---
# Зупинити, якщо val_loss не падає 5 епох
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
# Зберігати ТІЛЬКИ найкращу модель
checkpoint = ModelCheckpoint('baseline_best.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
# --- Навчання ---
print("🚀 Початок навчання...")
history = model.fit(train_gen, validation_data=test_gen, epochs=20,callbacks=[early_stop, checkpoint])
#model.save('segmentation_model.h5')
#print("💾 Модель збережено як segmentation_model.h5")

# --- Візуалізація результатів ---
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Тренування')
plt.plot(history.history['val_accuracy'], label='Валідація')
plt.title("Точність моделі")
plt.xlabel("Епоха")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Val')
plt.title('Loss')
plt.legend()
plt.show()
#plt.show()

# --- Передбачення ---
#class_indices = {v: k for k, v in test_gen.class_indices.items()}
#batch = next(test_gen)
#images, labels = batch
#predictions = model.predict(images)
#pred_classes = np.argmax(predictions, axis=1)
#true_classes = np.argmax(labels, axis=1)

#plt.figure(figsize=(12, 6))
#for i in range(5):
 #   plt.subplot(1, 5, i + 1)
  #  plt.imshow(images[i])
   # true_label = class_indices[true_classes[i]]
    #pred_label = class_indices[pred_classes[i]]
    #confidence = np.max(predictions[i]) * 100
    #color = 'green' if true_label == pred_label else 'red'
    #plt.title(f"T: {true_label}\nP: {pred_label}\n({confidence:.1f}%)", color=color)
    #plt.axis('off')
#plt.tight_layout()
#plt.show()

# --- 6. Розширена перевірка (Те, що ти просив) ---
def predict_and_show(model, generator, num_samples=3):
    # Отримуємо імена класів (напр. ['buildings', 'forest', ...])
    class_labels = list(generator.class_indices.keys())

    # Беремо один батч
    images, labels = next(generator)

    # Робимо передбачення
    preds = model.predict(images)

    for i in range(num_samples):
        img = images[i]
        true_label_idx = np.argmax(labels[i])
        true_label = class_labels[true_label_idx]

        # Ймовірності для цього зображення
        probs = preds[i]
        pred_label_idx = np.argmax(probs)
        pred_label = class_labels[pred_label_idx]

        # Колір заголовка: зелений якщо вгадав, червоний якщо ні
        col = 'green' if true_label_idx == pred_label_idx else 'red'

        # --- Малюємо ---
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))

        # Картинка
        ax[0].imshow(img)
        ax[0].axis('off')
        ax[0].set_title(f"True: {true_label}\nPred: {pred_label}", color=col, fontsize=14)

        # Стовпчикова діаграма (Bar Chart)
        y_pos = np.arange(len(class_labels))
        ax[1].barh(y_pos, probs, align='center', color='skyblue')
        ax[1].set_yticks(y_pos)
        ax[1].set_yticklabels(class_labels)
        ax[1].invert_yaxis()  # Щоб перший клас був зверху
        ax[1].set_xlabel('Probability (0-1)')
        ax[1].set_xlim(0, 1)
        ax[1].set_title(f"Confidence Levels")

        plt.tight_layout()
        plt.show()  # Відкриє вікно


# Запускаємо перегляд
print("👁️ Візуалізація передбачень...")
predict_and_show(model, test_gen, num_samples=5)
