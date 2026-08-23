# Dog Breed Image Classifier

Compares three pretrained CNNs — **VGG-16**, **ResNet-18**, and **AlexNet** — on pet images to measure how well each model identifies dogs, dog breeds, and non-dog objects.

This is a completed project from the Udacity *AI Programming with Python* Nanodegree. The application code, evaluation pipeline, and reported results are my work.

## What it does

1. Reads filenames such as `Boston_terrier_02259.jpg` and turns them into ground-truth labels (`boston terrier`).
2. Classifies each image with a CNN pretrained on ImageNet (PyTorch).
3. Checks whether the predicted label matches the filename label.
4. Uses `dognames.txt` to decide whether the true label and the prediction are dogs, independent of breed.
5. Prints counts and percentages so the three architectures can be compared.

## Results

Evaluated on **40 pet images** (30 dogs, 10 non-dogs) and **4 uploaded images** (2 golden retrievers, 1 rabbit, 1 coffee mug).

### Pet images

| Model   | Label match | Correct dogs | Correct breed | Correct not-dogs | Runtime |
| ------- | ----------: | -----------: | ------------: | ---------------: | ------: |
| VGG     |       87.5% |        100.0% |         93.3% |           100.0% |      20s |
| ResNet  |       82.5% |        100.0% |         90.0% |            90.0% |       5s |
| AlexNet |       75.0% |        100.0% |         80.0% |           100.0% |       3s |

**VGG** was the most accurate. **AlexNet** was the fastest. **ResNet** sat in the middle on accuracy and was much faster than VGG.

All three models always recognized dogs as dogs. Breed mistakes were typically close relatives (for example great pyrenees vs kuvasz, beagle vs walker hound).

### Uploaded images

| Model   | Label match | Notes |
| ------- | ----------: | ----- |
| VGG     |      100.0% | Correct on both dogs, the rabbit, and the coffee mug |
| ResNet  |       75.0% | Labeled the rabbit as a hare; still correctly not a dog |
| AlexNet |       75.0% | Same rabbit / hare miss as ResNet |

Full printed output is in `vgg_pet-images.txt`, `resnet_pet-images.txt`, `alexnet_pet-images.txt`, and the matching `*_uploaded-images.txt` files. A short write-up of the uploaded-image questions is in `check_images.txt`.

## Skills demonstrated

- Python 3: `argparse`, dictionaries, file I/O, and modular functions
- Transfer learning with pretrained PyTorch / torchvision models
- Image preprocessing (resize, center crop, ImageNet normalization)
- Evaluation metrics: label match, dog vs not-dog, and breed accuracy
- Command-line tooling and batch comparison scripts

## Project layout

```text
check_images.py                  # entry point: runs the full pipeline
get_input_args.py                # --dir, --arch, --dogfile
get_pet_labels.py                # labels from filenames
classify_images.py               # CNN inference + label comparison
adjust_results4_isadog.py        # dog / not-dog flags from dognames.txt
calculates_results_stats.py      # counts and percentages
print_results.py                 # summary and misclassifications
classifier.py                    # VGG / ResNet / AlexNet wrapper
test_classifier.py               # single-image smoke test
dognames.txt                     # dog breed names used for is-a-dog checks
imagenet1000_clsid_to_human.txt  # ImageNet class id → name
pet_images/                      # 40-image evaluation set (add locally)
uploaded_images/                 # custom test images (add locally)
run_models_batch.sh              # all 3 models on pet_images/
run_models_batch_uploaded.sh     # all 3 models on uploaded_images/
```

## Setup

Python 3.10+ and a virtual environment are recommended. The first run downloads the pretrained weights.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

CPU works. A GPU makes VGG noticeably faster.

## Add images

The image folders are empty in this repository. The original 40-image set came from the Udacity workspace and is not redistributed here.

Name files `{label}_{id}.jpg`, using underscores between words in the label:

```text
pet_images/Boston_terrier_02259.jpg
pet_images/Golden_retriever_05195.jpg
pet_images/cat_01.jpg

uploaded_images/Golden_retriever_01.jpg
uploaded_images/Rabbit_01.jpg
uploaded_images/Coffee_mug_01.jpg
```

`test_classifier.py` expects `pet_images/Collie_03797.jpg`.

## Run

One model:

```bash
python check_images.py --dir pet_images/ --arch vgg --dogfile dognames.txt
```

`--arch` can be `vgg`, `resnet`, or `alexnet`. Defaults are `pet_images/`, `vgg`, and `dognames.txt`.

All three models:

```bash
chmod +x run_models_batch.sh run_models_batch_uploaded.sh
./run_models_batch.sh
./run_models_batch_uploaded.sh
```

Single-image check:

```bash
python test_classifier.py
```

## How the pipeline works

```text
filenames → pet labels
                ↓
        pretrained CNN labels
                ↓
     match?  +  is-a-dog flags
                ↓
     counts, percentages, printout
```

Each results entry is a list:

| Index | Meaning |
| ----- | ------- |
| 0 | Pet label from the filename |
| 1 | Classifier label |
| 2 | 1 if the labels match, else 0 |
| 3 | 1 if the pet label is a dog |
| 4 | 1 if the classifier label is a dog |

## License

MIT. Pretrained ImageNet weights and the original lab starter files belong to their respective owners.
