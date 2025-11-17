from abc import ABC, abstractmethod
import time
import numpy as np
from tensorflow.keras.callbacks import ReduceLROnPlateau
from evaluation.metrics import evaluate_multilabel, get_mean_curves
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint, TensorBoard, Callback
import os
from tensorflow.keras.utils import plot_model

class BaseModel(ABC):
    def __init__(self, name="BaseModel"):
        self.model = None
        self.name = name

    @abstractmethod
    def build(self, input_shape, num_labels):
        pass

    def plot(self):
        if self.model is not None:
            plot_model(self.model, show_shapes=True)

    def train(self, dataset, epochs, val_dataset=None, run_folder=None):
        start = time.time()

        callbacks = []

        # ReduceLROnPlateau Callback
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            verbose=1,
            min_lr=1e-6
        )

        callbacks.append(reduce_lr)

        # ModelCheckpoint (bestes Modell speichern)
        if run_folder:
            checkpoint_path = os.path.join(run_folder, f"best_model_{self.name}.h5")
            checkpoint = ModelCheckpoint(
                filepath=checkpoint_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
            callbacks.append(checkpoint)

        #fit
        history = self.model.fit(
            dataset,
            epochs=epochs,
            verbose=1,
            validation_data=val_dataset,
            callbacks=callbacks
        )

        # Lernraten pro Epoche erfassen

        lr_history = history.history.get("learning_rate")
        if lr_history is None:
            lr_var = getattr(self.model.optimizer, "learning_rate", None)
            if lr_var is not None:
                lr_value = float(K.get_value(lr_var))
            else:
                lr_value = 0.0
            lr_history = [lr_value] * len(history.history.get("loss", []))

        auc_history = history.history.get('roc_auc', [])
        pr_auc_history = history.history.get("pr_auc", [])
        total_train_time = time.time() - start

        return total_train_time, auc_history, pr_auc_history, lr_history

    def evaluate_and_collect(self, test_dataset, pooling_type=None, num_heads=None):
        Y_pred = self.model.predict(test_dataset)
        Y_true = np.concatenate([y.numpy() for _, y in test_dataset], axis=0)

        roc_auc, pr_auc = evaluate_multilabel(Y_true, Y_pred)
        fpr, tpr, recall, precision = get_mean_curves(Y_true, Y_pred)

        result = {
            "Modell": self.name,
            "ROC-AUC": round(roc_auc, 4),
            "PR-AUC": round(pr_auc, 4),
            "Y_pred": Y_pred,
            "Y_true": Y_true,
            "fpr": fpr,
            "tpr": tpr,
            "recall": recall,
            "precision": precision
        }

        if pooling_type is not None:
            result["Pooling"] = pooling_type
        elif num_heads is not None:
            result["Num Heads"] = num_heads

        return result
