# General

## A Unified [End Model](https://github.com/JieyuZ2/wrench/blob/main/wrench/endmodel/end_model.py)

For pytorch-based models, wrench supports change **optimizer**, **lr scheduler**, and **backbone** by arguments, we take the `EndClassifierModel` as an example.

### Optimizer & LR Scheduler

We adopt optimizer and lr scheduler in [pytorch](https://pytorch.org/). For example, if we want to use `Adam` optimizer, with `lr=1e-2` and `weight_decay=1e-5`, we could do

```python
model = EndClassifierModel(
    batch_size=128,
    test_batch_size=512,
    n_steps=10000,
    backbone='MLP',
    optimizer='Adam',
    optimizer_lr=1e-2,
    optimizer_weight_decay=0.0,
)
```
or
```python
model = EndClassifierModel(
    batch_size=128,
    test_batch_size=512,
    n_steps=10000,
    backbone='MLP',
)
model.fit(
    dataset_train=train_data,
    y_train=aggregated_hard_labels,
    dataset_valid=valid_data,
    optimizer='Adam',
    optimizer_lr=1e-2,
    optimizer_weight_decay=0.0,
)
```

Similarly, for lr scheduler, if we want to use `StepLR` with `step_size=10`, we could dp

```python
model = EndClassifierModel(
    batch_size=128,
    test_batch_size=512,
    n_steps=10000,
    backbone='MLP',
    optimizer='Adam',
    optimizer_lr=1e-2,
    optimizer_weight_decay=0.0,
    use_lr_scheduler=True,
    lr_scheduler='StepLR',
    lr_scheduler_step_size=10,
)
```
or
```python
model = EndClassifierModel(
    batch_size=128,
    test_batch_size=512,
    n_steps=10000,
    backbone='MLP',
    use_lr_scheduler=True,
)
model.fit(
    dataset_train=train_data,
    y_train=aggregated_hard_labels,
    dataset_valid=valid_data,
    optimizer='Adam',
    optimizer_lr=1e-2,
    optimizer_weight_decay=0.0,
    lr_scheduler='StepLR',
    lr_scheduler_step_size=10,
)
```
**Note that the argument `use_lr_scheduler` should be set to `True` when initializing the model**

### BackBone

The `EndClassifierModel` supports three backbones, i.e., `LogReg` (Logistic Regression), `MLP` and `BERT`. We take `BERT` as an example:

```python
model = EndClassifierModel(
    batch_size=128,
    test_batch_size=512,
    n_steps=10000,
    backbone='BERT',
    backbone_model_name='bert-based-uncased',
)
```
We list the parameter for the three backbones as below:

#### `LogReg`

no parameters

#### `MLP`

`hidden_size`: the number of neurons of the hidden layer, default is 100.

`dropout`: default is 0.0.

#### `BERT`

**Note that wrench will automatically decide which `BERT` model to use for different tasks. That is, for text classification, it uses `BertTextClassifier`; for relation classification, it uses `BertRelationClassifier`.**

`model_name`: the name of pretrained models in [HuggingFace](https://huggingface.co/models), default is `'bert-base-cased'`.

`fine_tune_layers`: default is -1, which means fine-tuning all layers. If `fine_tune_layers>=0`, the last `fine_tune_layers` layers will be fine-tuned.

`max_length`: for `BertTextClassifier` only, how many tokens to be considered.

# Classification

## Label Model

### [Majority Voting / Weighted Majority Voting](https://github.com/JieyuZ2/wrench/blob/main/wrench/labelmodel/majority_voting.py)

No parameters

### [Dawid-Skene Model](https://github.com/JieyuZ2/wrench/blob/main/wrench/labelmodel/dawid_skene.py)

`n_epochs`: the maximum number of epochs.

`tolerance`: the learning will be terminated when the differences of parameters are less than `tolerance`.

### [Data Programming](https://github.com/JieyuZ2/wrench/blob/main/wrench/labelmodel/generative_model.py)

`n_epochs`: the number of epochs.

`lr`: the learning rate.

`l2`: the weight of regularization term.

### [Snorkel](https://github.com/JieyuZ2/wrench/blob/main/wrench/labelmodel/snorkel.py)

`n_epochs`: the number of epochs.

`lr`: the learning rate.

`l2`: the weight of the regularization term.

### [FlyingSquid](https://github.com/JieyuZ2/wrench/blob/main/wrench/labelmodel/flyingsquid.py)

No parameters

## End Model

### Logistic Regression, MLP and BERT (see above)

### [COSINE](https://github.com/JieyuZ2/wrench/blob/main/wrench/endmodel/cosine.py)

**`Cosine` is a pytorch-based model, so the optimizer, lr scheduler and backbone could be changed in the same way as `EndClassifierModel`, but `Cosine` does not support `LogReg` as backbone.**

`teacher_update`: The number of steps for updating the teacher model.

`margin`: The distance threshold for calculating the contrastive loss.

`thresh`: The threshold for sampling high-confidence data.

`lamda`: The weight for confident regularization loss.

## Joint Model

### [Denoise](https://github.com/JieyuZ2/wrench/blob/main/wrench/classification/denoise.py)

**`Denoise` is a pytorch-based model, so the optimizer, lr scheduler and backbone could be changed in the same way as `EndClassifierModel`, but `Cosine` does not support `BERT` as backbone.**

`alpha`: The moving weight for aggregating the prediction of the current epoch and the previous epoch.

`c1`: The weight for the loss on the rule denoising module.

`c2`: The weight for the loss on the feature-based neural classifier module.

`hidden_size`: The dimension of hidden layers in the label denoiser and the feature-based neural classifier.

# Sequence Tagging

## Label Model