# fastText on AG News: Re-implementation, Ablation and Typo Robustness

I re-implemented fastText from the paper [*Bag of Tricks for Efficient Text Classification*](https://arxiv.org/abs/1607.01759) (Joulin et al., 2016), took it apart to see which pieces matter, and then tried to break it with messy text.

## Model

fastText is surprisingly simple. Every word and word pair (bigram) gets a small vector, the vectors of a piece of text are averaged, and a single linear layer picks the class. There is no hidden activation and no attention.

I wrote it in PyTorch and trained it on AG News, a four-class news topic dataset, with 108,000 training, 12,000 validation and 7,600 test examples. I used 10-dimensional vectors, 5 epochs, SGD with a linearly decaying learning rate, and 1M hash buckets for bigrams (the paper uses 10M).

## Reproduction

| Model | My accuracy | Paper |
|---|---|---|
| Without bigrams | 91.17 | 91.5 |
| With bigrams | 92.11 | 92.5 |

Yes, to within about 0.4 points. My first attempt with a batch size of 256 fell further short, and moving to smaller batches closed most of the gap.

## Ablation study

I changed one thing at a time and ran each setup with 3 seeds (mean ± standard deviation).

| Variant | Test accuracy (%) |
|---|---|
| Baseline (bigrams, dim 10, average, 1M buckets) | 92.11 ± 0.10 |
| No bigrams | 91.26 ± 0.05 |
| Vector size 50 | 92.21 ± 0.15 |
| Vector size 200 | 92.19 ± 0.15 |
| Max pooling instead of average | 85.46 ± 0.14 |
| 100k buckets | 91.72 ± 0.15 |
| 10k buckets | 90.92 ± 0.08 |

What stood out to me was how little a bigger model helped. Going from 10 to 200 dimensions took training from about 14 to 133 seconds for almost no gain. Averaging mattered far more: replacing it with max pooling cost nearly 7 points. Shrinking the hash table also hurt, and with 10k buckets the bigrams did more harm than not having them at all.

## Effect of typos

Real text is rarely clean, so I added artificial typos to the test set (swapped, dropped, repeated or replaced letters). The typo rate is the chance that a word of three or more letters gets one.

At first fastText looked very sturdy: with 20% typos it only dropped from 92.11 to 90.79. My guess was that long inputs have enough undamaged words to give the topic away. So I cut each test item down to its first few words, and the picture changed.

| Words kept | No typos | 20% typos | 40% typos |
|---|---|---|---|
| 5 | 75.25 | 70.76 | 64.19 |
| 10 | 83.50 | 80.12 | 75.25 |
| All | 92.11 | 90.79 | 88.08 |

At 40% typos, full text lost about 4 points, while 5-word text lost about 11.

## Improving robustness

I tested two ideas, alone and together:

- **Character n-grams** (3 to 5 letters), so that a misspelled word still shares pieces with the correct one. This idea comes from related fastText work by Bojanowski et al.
- **Noisy training**, where the training data has typos in 20% of words.

The character n-gram models used 2M hash buckets instead of 1M.

| Words | Typos | Baseline | Char n-grams | Noisy training | Both |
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

Under heavy typos, combining both worked best, lifting 5-word accuracy from 64.19 to 69.79. It isn't free, though: on clean, full-length text it lost about 1 point. Noisy training on its own was the gentler option, and it did best on short, clean text.

So I wouldn't call any one method the winner. The right choice depends on how messy and how short your text is.

## Code

Everything was run on a Colab GPU. The notebook uses PyTorch, Hugging Face `datasets`, NumPy and pandas.
