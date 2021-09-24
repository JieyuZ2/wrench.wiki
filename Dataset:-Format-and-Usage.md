# Classification

We currently have `TextDataset` for text classification, `RelationDataset` for text relation classification and `NumericDataset` for tabular data classification. Note that any new type of dataset can be converted into `NumericDataset` with numeric features/pre-trained embeddings.

## General

### Format

In general, data are stored in json files. We highly recommend that train/valid/test data are stored in three different json files. Each json file contains a dictionary that looks like

```
{
    "0":{ # data id
        "label": 0, # (int) ground truth label, start from 0
        "weak_labels": [0, -1, 0, 1], # (List(int)) weak supervision labels, start from -1. -1 is ABSTAIN, 0...k are labels
        "data": { # dataset specific raw data dictionary
            ...
        },
    },
    ...
}
```


In addition, a `label.json` file is required which basically contains a dictionary mapping label id (start from 0) to label surface name.

The file structure should be like

```
datasets 
     -- data name (for example, yelp)
         |-- label.json
         |-- train.json
         |-- valid.json
         |-- test.json
```

### Usage

Than the dataset can be loaded by

```python
dataset_path = 'datasets/yelp'
train_data = TextDataset(path=dataset_path, split='train')
valid_data = TextDataset(path=dataset_path, split='valid')
test_data = TextDataset(path=dataset_path, split='test')
)
```

For classification, we also support multiple feature extractors. We take BERT embedding extractor as an example

```python
extractor_fn = train_data.extract_feature(extract_fn='bert', model_name='bert-base-uncased', return_extractor=True)
valid_data.extract_feature(extract_fn=extractor_fn, return_extractor=False)
test_data.extract_feature(extract_fn=extractor_fn, return_extractor=False)
)
```

After calling `extract_feature`, the extracted features are stored in, for example, `train_data.features`.

## NumericDataset

Each train/valid/test json file contains a dictionary:

```
{
    "0":{
        "label": 0,
        "weak_labels": [0, -1, 0, 1],
        "data": {
            "feature": [0, 1, 0.1]
        },
    },
    "1":{
        "label": 1,
        "weak_labels": [-1, 1, -1, 1],
        "data": {
            "feature": [1, 0, 0.2]
        },
    }
    ...
}
```

The `NumericDataset` only has a default feature extractor, which directly copy the `feature` stored in json to dataset's `features` attribute.

```python
data.extract_feature(extract_fn=None, return_extractor=False)
```

## TextDataset

Each train/valid/test json file contains a dictionary:

```
{
    "0":{
        "label": 0,
        "weak_labels": [0, -1, 0, 1],
        "data": {
            "text": "this is an example"
        },
    },
    "1":{
        "label": 1,
        "weak_labels": [-1, 1, -1, 1],
        "data": {
            "text": "this is another example"
        },
    }
    ...
}
```

The `TextDataset` has following feature extractors (`extract_fn` argument):

`'bow'`: bag of words feature extractor, based on `sklearn.feature_extraction.text.CountVectorizer`.

`'tfidf'`: TF-IDF feature extractor, based on `sklearn.feature_extraction.text.TfidfVectorizer`.

`'sentence_transformer'`: sentence transformer feature extractor, based on [SentenceTransformers](https://www.sbert.net/).

`'bert'`: BERT-based feature extractor, based on [HuggingFace](https://huggingface.co/).

## RelationDataset

Each train/valid/test json file contains a dictionary:

```
{
    "0":{
        "label": 1,
        "weak_labels": [1, -1, 1, 1],
        "data": {
            "text": "AA is a BB.",
            "entity1": "AA",
            "entity2": "BB",
            "span1": [0, 2],  # character-level span
            "span2": [8, 10], # character-level span
        },
    },
    ...
}
```

The `RelationDataset` has following feature extractors (`extract_fn` argument):

`'bert'`: BERT-based feature extractor, based on [HuggingFace](https://huggingface.co/) and [R-BERT](https://github.com/monologg/R-BERT).




