import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import datetime
import glob
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

def main():
    print("====================================================")
    print("Project 13: TensorBoard Logging Visualizer")
    print("Goal: Monitor training metrics using TensorBoard logs")
    print("====================================================\n")

    # 1. Load and Preprocess MNIST Dataset
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0

    print(f"Train size: {x_train.shape[0]} images | Test size: {x_test.shape[0]} images")

    # 2. Build the Neural Network Model
    model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(28, 28)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # 3. Configure TensorBoard Callback with a Unique Run ID
    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.path.join(script_dir, "logs")
    
    # Use datetime stamp to prevent WinError 5 Permission / Locking Errors
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_log_dir = os.path.join(log_dir, run_id)

    print(f"TensorBoard log directory set to: {run_log_dir}")
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir=run_log_dir,
        histogram_freq=1,
        write_graph=True,
        update_freq='epoch'
    )

    # 4. Train the Model with Keras TensorBoard Callback
    epochs = 5
    print("\nStarting model training...")
    history = model.fit(
        x_train, y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=128,
        verbose=1,
        callbacks=[tensorboard_callback]
    )
    print("Model training completed successfully.\n")

    # 5. Programmatically Parse TensorBoard tfevents Logs
    print("Parsing TensorBoard binary tfevents logs...")
    
    train_loss_dict = {}
    train_acc_dict = {}
    val_loss_dict = {}
    val_acc_dict = {}

    # Find and parse event files under our specific run_log_dir
    event_files = glob.glob(os.path.join(run_log_dir, "**", "events.out.tfevents.*"), recursive=True)
    print(f"Found {len(event_files)} TensorBoard event file(s). Parsing metrics...")

    for file_path in event_files:
        normalized_path = file_path.replace("\\", "/")
        is_train = "train" in normalized_path.split("/")
        is_val = "validation" in normalized_path.split("/")
        
        try:
            for event in tf.compat.v1.train.summary_iterator(file_path):
                step = event.step
                for value in event.summary.value:
                    tag = value.tag
                    
                    # Extract the numerical value from simple_value or tensor
                    val = None
                    if value.HasField('simple_value'):
                        val = value.simple_value
                    elif value.HasField('tensor'):
                        try:
                            # Convert tensor proto to numpy array/float
                            val = float(tf.make_ndarray(value.tensor))
                        except Exception:
                            pass
                    
                    if val is not None:
                        if 'loss' in tag:
                            if is_train:
                                train_loss_dict[step] = val
                            elif is_val:
                                val_loss_dict[step] = val
                        elif 'accuracy' in tag or 'acc' in tag:
                            if is_train:
                                train_acc_dict[step] = val
                            elif is_val:
                                val_acc_dict[step] = val
        except Exception as e:
            print(f"Warning parsing file {file_path}: {e}")

    # Extract sorted steps and values
    tb_train_steps = sorted(train_loss_dict.keys())
    tb_train_loss = [train_loss_dict[s] for s in tb_train_steps]
    tb_train_acc = [train_acc_dict[s] for s in sorted(train_acc_dict.keys())]

    tb_val_steps = sorted(val_loss_dict.keys())
    tb_val_loss = [val_loss_dict[s] for s in tb_val_steps]
    tb_val_acc = [val_acc_dict[s] for s in sorted(val_acc_dict.keys())]

    print(f"Extracted train losses from TensorBoard: {tb_train_loss}")
    print(f"Extracted train accuracies from TensorBoard: {tb_train_acc}")
    print(f"Extracted val losses from TensorBoard: {tb_val_loss}")
    print(f"Extracted val accuracies from TensorBoard: {tb_val_acc}\n")

    # 6. Visualization
    print("Generating validation plot...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs_range = range(1, epochs + 1)

    # Plot Loss Comparison
    ax1.plot(epochs_range, history.history['loss'], 'o-', label='Keras History Loss', color='#1a73e8')
    if tb_train_loss:
        tb_epochs = [x + 1 for x in range(len(tb_train_loss))]
        ax1.plot(tb_epochs, tb_train_loss, 'x--', label='TensorBoard Parsed Loss', color='#d93025', markersize=10)
    ax1.set_title('Loss Verification (History vs TensorBoard)', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend()

    # Plot Accuracy Comparison
    ax2.plot(epochs_range, history.history['accuracy'], 'o-', label='Keras History Accuracy', color='#1e8e3e')
    if tb_train_acc:
        tb_epochs = [x + 1 for x in range(len(tb_train_acc))]
        ax2.plot(tb_epochs, tb_train_acc, 'x--', label='TensorBoard Parsed Acc', color='#e37400', markersize=10)
    ax2.set_title('Accuracy Verification (History vs TensorBoard)', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plot_path = os.path.join(script_dir, 'tensorboard_results.png')
    plt.savefig(plot_path, dpi=150)
    print(f"Visualization saved to: {plot_path}")
    print("====================================================")

if __name__ == "__main__":
    main()
