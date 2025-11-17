from keras.optimizers import Adam
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.metrics import AUC
from sklearn.metrics import roc_auc_score, average_precision_score
import numpy as np

from .base_model import BaseModel

class ModelChoiDouble(BaseModel):
    def __init__(self):
        super().__init__(name="ModelChoiDouble")

    def build(self, input_shape, num_labels):
        inputs = keras.Input(shape=input_shape)

        # Layer 1
        # input shape: (96, 2732)
        x = layers.Conv2D(128, (3, 3), use_bias=False, padding="same")(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((2, 5))(x)
        x = layers.Dropout(0.5)(x)

        # Layer 2
        # input shape: (48, 546)
        x = layers.Conv2D(384, (3, 3), use_bias=False, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((4, 6))(x)
        x = layers.Dropout(0.5)(x)

        # Layer 3
        # input shape: (12, 91)
        x = layers.Conv2D(768, (3, 3), use_bias=False, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((3, 9))(x)
        x = layers.Dropout(0.5)(x)

        # Layer 4
        # input shape: (4, 10)
        x = layers.Conv2D(2048, (3, 3), use_bias=False, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((4, 10))(x)
        x = layers.Dropout(0.5)(x)

        # Output Layer
        # input shape: (1, 1)
        x = layers.Flatten()(x)  # x.shape wird (batch_size, 2048)
        x = layers.Dense(num_labels, activation="sigmoid")(x)

        self.model = keras.Model(inputs=inputs, outputs=x)

        self.model.compile(
            optimizer=Adam(learning_rate=1e-3),
            loss="binary_crossentropy",
            metrics=[
                AUC(multi_label=True, name="roc_auc"),
                AUC(curve='PR', multi_label=True, name="pr_auc")
            ]
        )
