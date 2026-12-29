# Improving the Robustness of fastText to Typographical Errors

*Bag of Tricks for Efficient Text Classification* (Joulin et al., 2016) presents fastText, a text classifier that averages the vectors of words and word pairs and passes the result to a single linear layer. Despite this simplicity, the paper reports that it is often on par with deep learning classifiers while being far faster. I re-implemented it in PyTorch on the AG News dataset and obtained 91.17% accuracy without bigrams and 92.11% with them, close to the paper's 91.5% and 92.5%.

---

While reading the paper, I observed that bigrams raised accuracy on all eight sentiment datasets, by 0.3 to 4.4 points (1.0 point on AG News). My own ablation agreed: removing them lowered accuracy from 92.11% to 91.26%. Since adding pieces of word order had helped, I decided to go one step further and add character n-grams, which are pieces of the words themselves, an idea drawn from related work by Bojanowski et al.

**On clean text, this did not help.** Accuracy was 90.96%, lower than the 92.11% of the model without them. Their value appeared when the text contained errors, because a misspelled word still shares many of its character pieces with the correct one.

---

To study this, I added artificial typos to the test data. On full news items the effect was small: with typos in 20% of the longer words, accuracy fell only from 92.11% to 90.79%. I suspected that the remaining correct words were making up for the damaged ones. I therefore limited the context to the first five words of each item, which is closer to a short message or a search query. With a 40% typo rate, accuracy now fell **from 75.25% to 64.19%**.

I also trained the model on text containing typos, so that it would see misspelled forms during training and not meet them for the first time at test. The results on five-word text with a 40% typo rate were as follows.

![Accuracy of each method on five-word text with a 40% typo rate](typo_results.png)

| Method | Accuracy (%) |
|---|---|
| Original model | 64.19 |
| Training on noisy text | 66.14 |
| Character n-grams | 68.44 |
| **Both combined** | **69.79** |

Combining the two recovered 5.6 points. The gain has a cost, since on clean, full-length text the combined model scored 91.12%, about one point below the original. Training on noisy text alone was a milder choice, reaching 91.89% on clean full text and 76.31% on clean five-word text, against 75.25% for the original.

---

My conclusion is that no single method is best in every setting. Where input is long and clean, the original fastText is sufficient. Where it is short and error-prone, character n-grams combined with noisy training are worth the small loss. These findings are limited to one dataset and artificial typos, and testing them on real user-written text would be the natural next step.
