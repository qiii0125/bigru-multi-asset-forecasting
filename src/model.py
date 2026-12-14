def build_bigru_model(
    look_back: int,
    units: int = 64,
    dropout: float = 0.2,
    learning_rate: float = 0.001,
):
    """Build a single-layer Bidirectional GRU regressor with MSE loss."""
    import tensorflow as tf
    from tensorflow.keras.layers import Bidirectional, Dense, Dropout, GRU, Input
    from tensorflow.keras.models import Sequential

    model = Sequential(
        [
            Input(shape=(look_back, 1)),
            Bidirectional(GRU(units, return_sequences=False), merge_mode="concat"),
            Dropout(dropout),
            Dense(1),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
    )
    return model
