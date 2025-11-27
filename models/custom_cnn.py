# models/custom_cnn.py
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input


def create_baseline_model(input_shape, num_classes):
    """
    Створює та повертає некомпільовану модель CNN.
    """
    model = Sequential([
        Input(shape=input_shape),

        # Block 1
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(2, 2),

        # Block 2
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(2, 2),

        # Block 3
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(2, 2),

        # Classification Head
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),  # Регуляризація (частково Етап 4, але корисно одразу)
        Dense(num_classes, activation='softmax')
    ])

    return model