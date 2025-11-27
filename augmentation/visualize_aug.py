import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
import numpy as np

# --- Налаштування ---
BASE_DIR = r"C:\Users\ivani\PycharmProjects\Deep Learn Computer Vision Project"
TRAIN_DIR = os.path.join(BASE_DIR, "seg_train")

# Налаштовуємо "жорстку" аугментацію
aug_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,      # Поворот до 40 градусів
    width_shift_range=0.2,  # Зсув по ширині
    height_shift_range=0.2, # Зсув по висоті
    shear_range=0.2,        # Викривлення
    zoom_range=0.2,         # Наближення
    horizontal_flip=True,   # Віддзеркалення
    fill_mode='nearest'     # Чим заповнювати пустоти
)

# Беремо випадкову картинку
class_names = os.listdir(TRAIN_DIR)
sample_class = class_names[0]
sample_img_name = os.listdir(os.path.join(TRAIN_DIR, sample_class))[0]
img_path = os.path.join(TRAIN_DIR, sample_class, sample_img_name)

# Завантажуємо
img = load_img(img_path, target_size=(150, 150))
x = img_to_array(img)
x = x.reshape((1,) + x.shape)

# Генеруємо 4 варіанти
print("🎨 Генеруємо приклади аугментації...")
plt.figure(figsize=(10, 10))
i = 0
for batch in aug_datagen.flow(x, batch_size=1):
    plt.subplot(2, 2, i + 1)
    img_plot = plt.imshow(batch[0])
    plt.axis('off')
    plt.title(f"Augmented {i+1}")
    i += 1
    if i % 4 == 0:
        break

plt.suptitle("Приклади Data Augmentation", fontsize=16)
plt.show()