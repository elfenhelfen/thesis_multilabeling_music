from keras.optimizers import Adam
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.metrics import AUC
from sklearn.metrics import roc_auc_score, average_precision_score
import numpy as np

from .base_model import BaseModel

class ModelChoiGlobal(BaseModel):
    def __init__(self, pooling_type="avg"):
        name = f"ModelChoiGlobal_{pooling_type}"
        super().__init__(name=name)
        self.pooling_type = pooling_type

    def build(self, input_shape, num_labels):
        inputs = keras.Input(shape=input_shape)

        # Layer 1
        x = layers.Conv2D(128, (3, 3), use_bias=False, padding="same")(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((2, 4))(x)
        x = layers.Dropout(0.5)(x)

        # Layer 2
        x = layers.Conv2D(384, (3, 3), use_bias=False, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((4, 5))(x)
        x = layers.Dropout(0.5)(x)

        # Layer 3
        x = layers.Conv2D(768, (3, 3), use_bias=False, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((3, 8))(x)
        x = layers.Dropout(0.5)(x)

        # Layer 4
        x = layers.Conv2D(2048, (3, 3), use_bias=False, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((4, 8))(x)
        x = layers.Dropout(0.5)(x)

        # Global Pooling
        if self.pooling_type == "avg":
            x = layers.GlobalAveragePooling2D()(x)
        elif self.pooling_type == "max":
            x = layers.GlobalMaxPooling2D()(x)
        else:
            raise ValueError(f"Invalid pooling_type: {self.pooling_type}")

        # Output Layer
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
