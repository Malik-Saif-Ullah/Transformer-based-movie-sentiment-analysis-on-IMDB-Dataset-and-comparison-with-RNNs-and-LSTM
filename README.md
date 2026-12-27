# Transformer Sentiment Analysis on IMDB and a Basic Vision Transformer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Malik-Saif-Ullah/Transformer-based-movie-sentiment-analysis-on-IMDB-Dataset-and-comparison-with-RNNs-and-LSTM/blob/main/notebooks/Transformer_Sentiment_and_ViT.ipynb)

Work for **CSE848 Class Activity and Assignment 3**.

* **Part 1.** A one block Transformer classifies IMDB movie reviews as positive or negative and is compared with the SimpleRNN and LSTM from Assignment 2, on the same data split, with attention heatmaps and predictions on five unseen reviews.
* **Part 2.** A basic Vision Transformer (ViT), trained from scratch with no pretrained weights, classifies Fashion MNIST images.

Click the badge to open the notebook in Google Colab, then choose **Runtime > Run all**. A GPU is optional but makes Part 2 much faster.

## Contents

* [Repository layout](#repository-layout)
* [Quick start](#quick-start)
* [Experimental setup](#experimental-setup)
* [Part 1 results](#part-1-results)
* [Part 1 discussion](#part-1-discussion)
* [Part 2: Vision Transformer](#part-2-vision-transformer)
* [Method notes](#method-notes)
* [Handout checklist](#handout-checklist)
* [References](#references)

## Repository layout

```
notebooks/
    Transformer_Sentiment_and_ViT.ipynb    the full project, runs top to bottom
results/                                   tables and figures written by the notebook
scripts/
    set_github_username.py                 fills in the Colab link
    update_readme.py                       copies results and text into this README
requirements.txt
README.md
```

## Quick start

**Colab (recommended).** Use the badge above. The notebook downloads both datasets through Keras, so the runtime needs internet access.

**Local.**

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/Transformer_Sentiment_and_ViT.ipynb
```

The notebook writes its tables and figures to `results/`. Seeds are fixed, but GPU kernels can still cause small run to run differences, and timings depend on the hardware.

## Experimental setup

**Part 1: IMDB sentiment**

| Item | Setting |
|:--|:--|
| Data | Keras IMDB, 5,000 word vocabulary, same seed 42 split as Assignment 2 |
| Subsets | 6,000 train, 1,500 validation, 2,000 test reviews, each padded or cut to 120 tokens |
| Embeddings | Token embedding of size 32 plus learned position embedding |
| Transformer | One block, 4 attention heads, skip connection and layer norm after attention and after the feed forward layers, Dense(64, ReLU) then Dense(32), masked average pooling, Dense(1, sigmoid) |
| Padding | Ignored in attention (key mask) and in pooling (masked mean) |
| Training | Adam, binary cross entropy, 3 epochs, batch size 128 |
| Compared with | SimpleRNN(32) and LSTM(32), retrained in the same notebook with the same settings |
| Reported | Test accuracy, F1, training time, parameter count, curves, five unseen reviews, attention heatmap |

**Part 2: Fashion MNIST ViT**

| Item | Setting |
|:--|:--|
| Data | 54,000 train, 6,000 validation (seed 42 split of the official training set), 10,000 official test images |
| Patches | 28 by 28 image cut into 16 patches of 7 by 7 pixels |
| Model | Linear patch embedding to 64 dimensions, class token, learned position embeddings, 3 pre norm Transformer blocks with 4 heads, feed forward width 128 with GELU, Dense(10, softmax) |
| Training | Adam (learning rate 0.001), sparse categorical cross entropy, batch size 128, 10 epochs by default |

## Part 1 results

<!-- RESULTS:START -->
_Not generated yet. Run the notebook, copy its `results` folder into this repository, then run `python scripts/update_readme.py`._
<!-- RESULTS:END -->

### Predictions for five unseen reviews

<!-- UNSEEN:START -->
_Not generated yet._
<!-- UNSEEN:END -->

### Attention heatmap

<!-- ATTENTION:START -->
_Not generated yet._
<!-- ATTENTION:END -->

## Part 1 discussion

<!-- ANALYSIS:START -->
_Not generated yet. It is written by the notebook from the observed numbers._
<!-- ANALYSIS:END -->

## Part 2: Vision Transformer

<!-- VIT:START -->
_Not generated yet._
<!-- VIT:END -->

## Method notes

* **Same split as Assignment 2.** The seed 42 permutations are drawn in the same order, so the training, validation and test reviews are identical. Validation reviews come from the official train split without overlap. The test set is evaluated once per model, after training, and never used to choose anything.
* **Unseen reviews.** The five reviews come from the 23,000 official test reviews left over after the 2,000 test reviews were drawn. They were not used for training, validation or testing.
* **Fair comparison.** SimpleRNN and LSTM are retrained here instead of copied from Assignment 2, so all three models share the same machine, seed and optimizer settings, and their training times are comparable.
* **Padding.** Keras pads at the front with id 0. The attention layer receives a key mask so that real words never attend to padding, and pooling averages over real tokens only.
* **Normalisation.** The text Transformer uses post norm (layer norm after each skip connection) as the handout specifies. The ViT uses the pre norm form of the original ViT.
* **Training time.** Wall clock time of `model.fit`, including the validation pass after every epoch, measured after one warm up so the first model is not penalised by start up cost. A Transformer and an LSTM can rank differently on CPU and GPU, so read the times as belonging to the hardware used.
* **Train accuracy in the tables** is measured again on the finished model. The value Keras reports during training is a running average over the epoch and understates the final fit.
* **Noise.** With 2,000 test reviews, accuracy has a sampling error of about 1 to 2 points at the 95% level. The discussion compares gaps against a rough noise band, and a supplementary run repeats all three models with five more seeds.
* **Attention.** The heatmap colours show attention relative to the uniform share 1/n, with a fixed scale, so a flat pattern looks flat. Attention weights show where the model looked and are not proof of why it decided.
* **ViT.** Trained from scratch, no augmentation, no CNN baseline, so the notebook makes no claim about how the ViT compares with a convolutional network. The class name "T shirt/top" is written without a hyphen.

## Handout checklist

| Required item | Where |
|:--|:--|
| Same data and split, 120 tokens, embeddings of size 32, position embeddings, shapes displayed | Notebook Section 2 |
| Transformer with 4 heads, skip connections, layer norm, feed forward Dense(64) then Dense(32), masked pooling, sigmoid output | Notebook Section 3 |
| Test accuracy, F1, training time, parameter count | Part 1 results table |
| Training and validation accuracy graphs | Figure 1 |
| Predictions for five unseen reviews | Unseen reviews table |
| Attention heatmap and which words receive attention | Attention section, Figures 4 and 5 |
| Comparison of the three models | Part 1 discussion, Figures 2 and 3 |
| Basic ViT on Fashion MNIST with patches and embeddings, no pretrained model | Part 2, Figures 6 to 9 |
| Working notebook | `notebooks/Transformer_Sentiment_and_ViT.ipynb` |

## References

* Vaswani et al., "Attention Is All You Need", NeurIPS 2017.
* Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", ICLR 2021.
* Jain and Wallace, "Attention is not Explanation", NAACL 2019.
* Wiegreffe and Pinter, "Attention is not not Explanation", EMNLP 2019.
