# fastText on AG News: Re-implementation, Ablation and Typo Robustness

A PyTorch re-implementation of fastText from [*Bag of Tricks for Efficient Text Classification*](https://arxiv.org/abs/1607.01759) (Joulin et al., 2016), followed by an ablation study and an extension on robustness to typographical errors.

## Model

fastText represents each word and word bigram as a vector, averages the vectors of a text and passes the result to a single linear layer with a softmax output. Bigrams are mapped to a fixed number of buckets by hashing.

## Experimental setup

| Item | Setting |
|---|---|
| Dataset | AG News (4 classes) |
| Split | 108,000 train, 12,000 validation, 7,600 test |
| Vocabulary | 62,644 tokens |
| Vector size | 10 |
| Bigram buckets | 1M (the paper uses 10M) |
| Optimiser | SGD with linearly decaying learning rate |
| Epochs | 5 |
| Batch size | 64 for the ablation and robustness studies |
| Hardware | Colab GPU |

Learning rates were selected on validation data.

## Reproduction

| Model | This implementation | Paper |
|---|---|---|
| Without bigrams | 91.17 | 91.5 |
| With bigrams | 92.11 | 92.5 |

Both results are within about 0.4 points of the paper. They were obtained with a batch size of 32.

## Ablation study

One component was changed at a time. Values are test accuracy as mean ± standard deviation over 3 seeds.

| Variant | Accuracy (%) |
|---|---|
| Baseline (bigrams, size 10, average, 1M buckets) | 92.11 ± 0.10 |
| Without bigrams | 91.26 ± 0.05 |
| Vector size 50 | 92.21 ± 0.15 |
| Vector size 200 | 92.19 ± 0.15 |
| Max pooling | 85.46 ± 0.14 |
| 100k buckets | 91.72 ± 0.15 |
| 10k buckets | 90.92 ± 0.08 |

- Removing bigrams lowers accuracy by 0.85 points.
- Larger vectors add about 0.1 points at a much higher training cost (about 14 s at size 10 and 133 s at size 200).
- Averaging is clearly better than max pooling.
- Fewer buckets cause more hash collisions and lower accuracy.

## Robustness to typos

Typos (swapped, dropped, repeated or replaced letters) were added to the test data. The typo rate is the probability that a word of three or more letters is altered. Shorter inputs were created by keeping only the first 5 or 10 words.

Two methods were evaluated, separately and together:

- **Character n-grams** of 3 to 5 letters (Bojanowski et al.), using a separate set of hashed features. These models used 2M buckets in total.
- **Noisy training**, with typos added to the training data at a rate of 20%.

| Words | Typo rate | Baseline | Char n-grams | Noisy training | Both |
|---|---|---|---|---|---|
| 5 | 0% | 75.25 | 74.39 | **76.31** | 74.73 |
| 5 | 20% | 70.76 | 71.85 | 72.00 | **72.41** |
| 5 | 40% | 64.19 | 68.44 | 66.14 | **69.79** |
| 10 | 0% | 83.50 | 82.70 | **84.28** | 83.21 |
| 10 | 20% | 80.12 | 80.54 | 81.25 | **81.68** |
| 10 | 40% | 75.25 | 78.41 | 76.67 | **79.47** |
| All | 0% | **92.11** | 90.96 | 91.89 | 91.12 |
| All | 20% | 90.79 | 90.50 | **90.95** | 90.49 |
| All | 40% | 88.08 | 89.68 | 88.64 | **90.04** |

## Conclusions

- Typos affect short texts much more than long ones: at a 40% rate, the baseline loses about 11 points on 5-word inputs and 4 points on full inputs.
- Combining both methods is most effective at a 40% typo rate, recovering 5.6 points on 5-word inputs.
- The combined model loses about 1 point on clean, full-length text.
- Noisy training alone performs best on clean, short inputs.

## Requirements

Python, PyTorch, Hugging Face `datasets`, NumPy and pandas. The code is provided in the accompanying notebook.
