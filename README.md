# Hand Gesture Recognition in Video

My engineering thesis at AGH University of Krakow: two deep learning models that recognise
27 gesture classes from short video clips, trained on the [Jester](https://www.qualcomm.com/developer/software/jester-dataset) dataset.

**Stack:** Python · TensorFlow / Keras 2.18 · Keras Tuner · OpenCV · pandas

> 🇵🇱 Praca inżynierska: rozpoznawanie gestów ręki w sekwencjach wideo za pomocą metod uczenia maszynowego.

## Results

| Model | Idea | Validation accuracy |
|---|---|---:|
| **3D CNN + LSTM** | Learns motion directly from stacked frames | about 0.89 |
| MobileNetV3-Large + LSTM | Image features per frame, then a sequence model | about 0.80 |

Accuracy is read from the training curves below.

**3D CNN + LSTM, training curves** (labels in Polish)

![Accuracy and loss of the 3D CNN model](3DCNN/results/training_plots-3dcnn.png)

**3D CNN + LSTM, normalised confusion matrix on the test set**

![Confusion matrix of the 3D CNN model](3DCNN/results/conf_mat_BEST_norm_test.png)

Most classes reach 0.82 to 0.97. The hardest pair is turning the hand clockwise and counterclockwise (0.75 and 0.73),
which the model confuses with each other. Plots for the other model are in [`MobileNetLSTM/results/`](MobileNetLSTM/results/).

## Repository layout

| Path | Contents |
|---|---|
| [`3DCNN/`](3DCNN/) | Training script and results of the 3D CNN + LSTM model |
| [`MobileNetLSTM/`](MobileNetLSTM/) | Training script and results of the MobileNetV3 + LSTM model |
| [`app/`](app/) | Webcam app for live recognition |
| [`utils/`](utils/) | Dataset preparation and recording your own samples |

## Setup

```bash
git clone https://github.com/hubertmaka/gesture-recognition.git
cd gesture-recognition
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Good to know

- Trained weights are not in the repository, so the webcam app needs a model you train first.
- The Jester videos must be downloaded separately. Only the annotations are included.
- The training scripts contain absolute paths from my training machine. Change them before running.

## License

GPL-3.0, see [LICENSE](LICENSE).
