# Fault Diagnosis of Oil-Immersed Transformers Using Transfer Learning

Classifying transformer oil images into **7 fault types** by fine-tuning and comparing **4 pretrained CNNs** (VGG16, AlexNet, DenseNet121, ResNet50) in PyTorch.

**Authors:** Krishna Shete, Joshith Puli

## Why this matters

Oil-immersed transformers are critical assets in power grids. Faults such as overheating or electrical discharge degrade the insulating oil, and catching them early prevents costly failures. Traditional diagnosis with dissolved gas analysis (Key Gas, Duval Triangle, Rogers Ratio) depends on expert interpretation and is slow. This project tests whether CNNs can automate fault classification from oil images.

## Fault classes

| Label | Fault type |
|---|---|
| A | Low energy discharge |
| B | Low temperature overheating |
| C | High energy discharge |
| D | High temperature overheating |
| E | Partial discharge |
| F | Normal (healthy) |
| G | Medium temperature overheating |

**Dataset:** 342 images split into 243 train, 47 validation and 52 test. The images are not included in this repository.

## Approach

1. **Augmentation (training only):** random resized crop to 224×224, horizontal flip and ±30° rotation, which matters with this little data.
2. **Preprocessing:** resize, center crop and ImageNet normalization for validation and test images.
3. **Transfer learning:** ImageNet-pretrained CNNs with the convolutional layers **frozen** and a new classifier head for 7 classes.
4. **Training:** Adam (lr 0.001), NLL loss with log-softmax, batch size 32, 25 epochs. The checkpoint with the best validation accuracy is saved.

## Results

| Model | Best validation accuracy |
|---|---|
| **VGG16** | **78.7%** |
| DenseNet121 | 76.6% |
| AlexNet | 74.5% |
| ResNet50 | 70.2% |

![Model accuracy comparison](images/model_accuracy_comparison.png)

**VGG16 test accuracy: 55.8%** on the 52 held-out test images.

![VGG16 training curves](images/vgg16_training_curves.png)

### Example prediction

The model outputs a probability for each fault type, so an engineer can see the most likely faults, not just one label.

![Example prediction](images/vgg16_prediction_example.png)

## Key findings

- **VGG16 performed best** among the four architectures on validation data. Its simple, deep stack of small filters transferred well to oil images.
- **The validation-to-test gap (78.7% vs. 55.8%) shows the limits of a small dataset.** With only 47 validation images, each image is worth about 2 percentage points, so validation accuracy is noisy and model selection can overfit to it.
- **Augmentation and frozen pretrained features** made it possible to train on just 243 images, but more real-world data is the clearest path to reliable accuracy.

## Repository structure

```
├── transformer_fault_diagnosis.ipynb   # data loading, training, model comparison, test evaluation, prediction
├── images/                             # charts used in this README
└── README.md
```

## How to run

1. Open the notebook in **Google Colab** with a GPU runtime.
2. Put the images in Google Drive as `Faults/train`, `Faults/valid` and `Faults/test`, each with class folders `A` to `G`, and update `data_dir` if needed.
3. Run all cells.

## Dataset

The dataset contains 342 transformer oil images across 7 fault classes
(243 train / 47 validation / 52 test). It is not included in this
repository due to its size.

**The dataset is available on request.** If you'd like to use it to
reproduce or extend this project, please contact me at
krishna.g.shete@gmail.com or via [LinkedIn](https://www.linkedin.com/in/krishnashete).

Expected folder structure:
Faults/
├── train/   A/ B/ C/ D/ E/ F/ G/
├── valid/   A/ B/ C/ D/ E/ F/ G/
└── test/    A/ B/ C/ D/ E/ F/ G/

**Libraries:** PyTorch, torchvision, scikit-learn, NumPy, Matplotlib, Pillow

## Next steps

- Collect more real-world transformer data and use k-fold cross-validation for more reliable estimates.
- Fine-tune the top convolutional layers instead of keeping all of them frozen, and add weight decay and early stopping.
- Save a deep copy of the best weights during training (`copy.deepcopy(model.state_dict())`). The current code keeps a reference that is overwritten by later epochs.
- Report per-class precision, recall and a confusion matrix on the test set.
- Try lightweight models (MobileNet, EfficientNet) for real-time monitoring, and combine image data with dissolved gas measurements.
