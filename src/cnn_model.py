"""
CNN Eye-State Classifier matching the original Kaggle notebook (`d-project.ipynb`).

Architecture (verified from Cell 4 of d-project.ipynb):
  Input(64, 64, 1)
  -> Conv2D(32, 3x3, relu) -> MaxPooling2D(2x2)
  -> Conv2D(64, 3x3, relu) -> MaxPooling2D(2x2)
  -> Conv2D(128, 3x3, relu) -> MaxPooling2D(2x2)
  -> Flatten()
  -> Dense(256, relu, name="eye_features")
  -> Dropout(0.6)
  -> Dense(1, sigmoid)

Total parameters: 1,272,833.
Class mapping verified from notebook Cell 13:
  0 -> Open (Awake)
  1 -> Closed (Sleepy)
"""

from __future__ import annotations

import config


def build_eye_state_cnn(learning_rate: float = config.LEARNING_RATE):
    """Build and compile the exact CNN architecture from d-project.ipynb."""
    from keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D
    from keras.models import Sequential
    from keras.optimizers import Adam

    model = Sequential(
        [
            Input(shape=(config.IMG_SIZE[0], config.IMG_SIZE[1], 1)),
            Conv2D(32, (3, 3), activation="relu"),
            MaxPooling2D(2, 2),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D(2, 2),
            Conv2D(128, (3, 3), activation="relu"),
            MaxPooling2D(2, 2),
            Flatten(),
            Dense(config.CNN_FEATURE_DIM, activation="relu"),
            Dropout(config.DROPOUT_RATE),
            Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn_feature_extractor(cnn_model):
    """
    Extract the 256-dimensional Dense feature representation prior to Dropout/Sigmoid
    for optional Hybrid CNN + LSTM temporal classification.
    """
    from keras.models import Model

    # Locate the Dense(256) layer reliably regardless of Keras auto-generated names
    feature_layer = None
    for layer in cnn_model.layers:
        if layer.__class__.__name__ == "Dense" and getattr(layer, "units", None) == config.CNN_FEATURE_DIM:
            feature_layer = layer
            break

    if feature_layer is None:
        raise ValueError(
            f"Could not find Dense({config.CNN_FEATURE_DIM}) feature layer in CNN model."
        )

    return Model(inputs=cnn_model.inputs, outputs=feature_layer.output)
