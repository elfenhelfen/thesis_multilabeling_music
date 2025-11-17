from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.metrics import AUC
from sklearn.metrics import roc_auc_score, average_precision_score
import numpy as np
from tensorflow.keras.layers import LayerNormalization, MultiHeadAttention, Dense

from .base_model import BaseModel

class ModelCNNAttention(BaseModel):
    def __init__(self, pooling_type="avg", num_heads=3, name="ModelCNNAttention"):
        super().__init__(name=name)
        self.model = None
        self.pooling_type = pooling_type
        self.num_heads = num_heads

    def build(self, input_shape, num_labels):
        inputs = keras.Input(shape=input_shape)

        # Layer 1
        x = layers.Conv2D(128, (3, 3), use_bias=False)(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((2, 4))(x)
        x = layers.Dropout(0.5)(x)

        # Layer 2
        x = layers.Conv2D(384, (3, 3), use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((4, 5))(x)
        x = layers.Dropout(0.5)(x)

        # Layer 3
        x = layers.Conv2D(768, (3, 3), use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((3, 8))(x)
        x = layers.Dropout(0.5)(x)

        # Layer 4
        x = layers.Conv2D(2048, (3, 3), use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((1, 1))(x)  # Anpassung von MaxPooling auf 1,1
        x = layers.Dropout(0.5)(x)

        # Feature Map wird flach gemacht, um sie dem Transformer zu übergeben
        x = layers.Reshape((-1, 2048))(x)

        # Transformer-Teil (Self-Attention)
        transformer_block = layers.MultiHeadAttention(num_heads=self.num_heads, key_dim=2048)(x, x)
        transformer_block = layers.LayerNormalization()(transformer_block)
        transformer_block = layers.Dropout(0.5)(transformer_block)

        # Global Average Pooling
        x = layers.GlobalAveragePooling1D()(transformer_block)
        # Output Layer (Multilabel classification with sigmoid)
        x = layers.Dense(num_labels, activation="sigmoid")(x)

        self.model = keras.Model(inputs=inputs, outputs=x)

        self.model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=[
                AUC(multi_label=True, name="roc_auc"),
                AUC(curve='PR', multi_label=True, name="pr_auc")
            ]
        )
