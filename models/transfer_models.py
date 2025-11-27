import tensorflow as tf
from tensorflow.keras.applications import VGG16, MobileNetV2, ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input


def build_transfer_model(model_name, input_shape, num_classes):
    """
    Завантажує Pretrained модель та додає нову голову для класифікації.
    model_name: 'VGG16', 'MobileNetV2', або 'ResNet50'
    """
    print(f"🏗️ Завантаження {model_name}...")

    # 1. Завантажуємо базову модель (без верхніх шарів)
    if model_name == 'VGG16':
        base_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name == 'MobileNetV2':
        base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name == 'ResNet50':
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
    else:
        raise ValueError("Невідома модель. Вибери VGG16, MobileNetV2 або ResNet50")

    # 2. "Заморожуємо" базову модель (Feature Extraction)
    # Ваги не будуть змінюватись під час першого етапу навчання
    base_model.trainable = False

    # 3. Додаємо власну голову
    x = base_model.output
    x = GlobalAveragePooling2D()(x)  # Замість Flatten, краще для transfer learning
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    # Збираємо модель до купи
    model = Model(inputs=base_model.input, outputs=predictions)

    return model, base_model