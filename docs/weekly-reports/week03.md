## Week 3

### What I did
- Started and completed **exp_02: baseline model training on the OriginalDataset**.
- Designed and implemented the `model.py` file using a ResNet-50 pretrained architecture for transfer learning.
- Configured the model to:
  - Load pretrained ImageNet weights.
  - Freeze all convolutional backbone layers to prevent overfitting.
  - Replace the final fully connected layer with a 4-class classifier for Alzheimer stage prediction.
- Updated `preprocessing.py` to extend the pipeline from exp_01:
  - Introduced train/validation split (80/20) using `random_split`.
  - Ensured reproducibility using a fixed random seed.
  - Created both `train_loader` and `val_loader` for proper evaluation.
- Fully restructured `train.py` into a complete training pipeline:
  - Implemented forward pass, loss computation, backward propagation, and optimizer step.
  - Added tracking of training loss, training accuracy, validation loss, and validation accuracy.
  - Implemented evaluation mode (`model.eval()`) with `torch.no_grad()` for validation phase.
  - Added logic to save the best model checkpoint based on validation accuracy, instead of saving the last epoch.
- Implemented class imbalance handling:
  - Computed class frequencies from dataset.
  - Applied class weights in `CrossEntropyLoss` to ensure minority classes contribute properly to learning.
- Executed full training on CPU:
  - Verified correct loading of pretrained ResNet weights.
  - Completed 5 training epochs successfully.
- Obtained baseline results:
  - Best Validation Accuracy: **60.39%**
  - Best Epoch: **2**
- Analyzed training vs validation behavior:
  - Observed that earlier versions without validation produced misleading high accuracy (~98%), indicating overfitting.
  - Confirmed that validation-based evaluation provides realistic performance.
- Updated `experiment-log.md` with a detailed description of exp_02:
  - Included configuration, method, metrics, results, observations, and decisions.
- Committed all changes to GitHub and created a tag (`exp_02`) to preserve this version as the official baseline.

### Problems faced
- Initial model training produced unrealistically high accuracy due to evaluation on training data only, requiring correction by introducing validation split.
- Training was slow on CPU, especially with ResNet-50, requiring careful monitoring and limiting epochs.
- Handling class imbalance required careful implementation to avoid bias toward majority classes.
- Ensuring correct data flow between preprocessing, model, and training scripts required debugging of imports and module structure.
- Managing Git commits and version control during rapid code updates required attention to avoid conflicts and maintain clean history.

### Plan for next week
- Start exp_03: training on AugmentedAlzheimerDataset.
- Modify preprocessing pipeline to support subset selection for large datasets.
- Create a balanced subset of augmented data for faster experimentation.
- Train the model on augmented data and compare results with exp_02 baseline.
- Analyze performance improvement due to increased data size and balance.

### Version Control
- Tag: `exp_02` — baseline model on OriginalDataset
