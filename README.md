# tensorflow-100-days-13-tensorboard-logging-visualizer

This repository demonstrates how to integrate and use the TensorBoard callback in TensorFlow 2 / Keras to log and monitor model metrics (loss and accuracy) during training. It is Project 13 of a 100-day TensorFlow coding challenge.

## Description
TensorBoard is TensorFlow's visualization toolkit. It enables tracking and visualizing metrics such as loss and accuracy, visualizing the model graph (ops and layers), and viewing histograms of weights, biases, or other tensors.

In this project:
1. **TensorBoard Callback Configuration**: Sets up the Keras `tf.keras.callbacks.TensorBoard` logger pointing to a local directory:
   ```python
   tensorboard_callback = tf.keras.callbacks.TensorBoard(
       log_dir="logs",
       histogram_freq=1,
       write_graph=True,
       update_freq='epoch'
   )
   ```
2. **Model Training**: Fits a basic Multilayer Perceptron (MLP) on the standard MNIST digits dataset, feeding metrics into TensorBoard at the end of each epoch.
3. **Programmatic Log Verification**: To verify integrity in headless environments, the script uses `tf.compat.v1.train.summary_iterator` to open the binary `tfevents` files, parse loss and accuracy data, and verify they match Keras training history.

## How to Run & View TensorBoard
1. Ensure dependencies are installed:
   ```bash
   pip install tensorflow matplotlib numpy
   ```
2. Train the model and write event logs:
   ```bash
   python main.py
   ```
3. To view the metrics dynamically in your browser, start the TensorBoard server:
   ```bash
   tensorboard --logdir=logs
   ```
4. Open the provided localhost URL (usually `http://localhost:6006/`) in your browser to inspect graphs, accuracy/loss curves, and weight distributions.

## Results and Visualizations
Running the training script outputs a verification plot `tensorboard_results.png` showing:
- **Loss Comparison**: Plots training loss recorded in history vs. parsed directly from TensorBoard's raw `tfevents` file.
- **Accuracy Comparison**: Plots training accuracy recorded in history vs. parsed directly from TensorBoard's raw `tfevents` file.

Both lines overlap perfectly, confirming the TensorBoard callback correctly captured and wrote the training progress.

![TensorBoard Results](tensorboard_results.png)

## Tags
`tensorflow2` `tensorboard` `logging` `visualization` `keras` `mlp` `metrics-tracking` `100-days-of-code` `python`
