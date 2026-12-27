# Transformer Based Movie Sentiment Analysis on IMDB, Comparison with RNN and LSTM, and a Basic Vision Transformer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Malik-Saif-Ullah/Transformer-based-movie-sentiment-analysis-on-IMDB-Dataset-and-comparison-with-RNNs-and-LSTM/blob/main/notebooks/Transformer_Sentiment_and_ViT.ipynb)

**CSE848 Class Activity and Assignment 3.** Open the notebook in Colab with the badge above, or use this link: [Transformer_Sentiment_and_ViT.ipynb](https://colab.research.google.com/github/Malik-Saif-Ullah/Transformer-based-movie-sentiment-analysis-on-IMDB-Dataset-and-comparison-with-RNNs-and-LSTM/blob/main/notebooks/Transformer_Sentiment_and_ViT.ipynb)

* **Part 1.** A one block Transformer classifies IMDB movie reviews as positive or negative and is compared with the SimpleRNN and LSTM from Assignment 2, on the same data split, with attention heatmaps and predictions on five unseen reviews.
* **Part 2.** A basic Vision Transformer (ViT), trained from scratch with no pretrained weights, classifies Fashion MNIST images.

## Results at a glance

| Model | Params | Train acc % | Val acc % | Test acc % | ±95% CI | Test F1 | Time (s) |
|---|---|---|---|---|---|---|---|
| SimpleRNN | 162,113 | 86.53 | 77.07 | 77.95 | 1.82 | 0.7663 | 13.4 |
| LSTM | 168,353 | 91.60 | 81.60 | 82.25 | 1.67 | 0.8115 | 3.5 |
| Transformer | 172,417 | 90.05 | 81.13 | 80.40 | 1.74 | 0.8255 | 19.0 |

Test accuracy has a 95% sampling interval of roughly ±1 to 2 points with 2,000 test reviews, so small gaps between models are not reliable on their own.

## Contents

* [How to run](#how-to-run)
* [Experimental setup](#experimental-setup)
* [Part 1 results](#part-1-results)
* [Predictions for five unseen reviews](#predictions-for-five-unseen-reviews)
* [Attention heatmap](#attention-heatmap)
* [Part 1 discussion](#part-1-discussion)
* [Part 2: Vision Transformer](#part-2-vision-transformer)
* [Method notes](#method-notes)
* [Handout checklist](#handout-checklist)
* [Repository layout](#repository-layout)
* [References](#references)

## How to run

**Colab.** Click the badge, then choose **Runtime > Change runtime type > T4 GPU** and **Runtime > Run all**. You only need to be signed in to Google. The notebook downloads both datasets through Keras.

**Local.**

```bash
pip install tensorflow numpy pandas scikit-learn matplotlib ipywidgets jupyterlab
jupyter lab notebooks/Transformer_Sentiment_and_ViT.ipynb
```

Seeds are fixed, but GPU kernels can still cause small run to run differences, and timings depend on the hardware.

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

**Part 2: Fashion MNIST ViT**

| Item | Setting |
|:--|:--|
| Data | 54,000 train, 6,000 validation (seed 42 split of the official training set), 10,000 official test images |
| Patches | 28 by 28 image cut into 16 patches of 7 by 7 pixels |
| Model | Linear patch embedding to 64 dimensions, class token, learned position embeddings, 3 pre norm Transformer blocks with 4 heads, feed forward width 128 with GELU, Dense(10, softmax) |
| Training | Adam (learning rate 0.001), sparse categorical cross entropy, batch size 128 |

## Part 1 results

The table is in [Results at a glance](#results-at-a-glance). Training curves and comparison charts:

**Figure 1: Transformer training and validation curves**

![Figure 1: Transformer training and validation curves](results/fig1_transformer_curves.png)

**Figure 2: validation accuracy per epoch, all three models**

![Figure 2: validation accuracy per epoch, all three models](results/fig2_val_accuracy_all.png)

**Figure 3: test F1 and training time**

![Figure 3: test F1 and training time](results/fig3_f1_and_time.png)

### Supplementary: seed variability (five extra seeds)

| Model | Test acc % (mean ± sd) | Test F1 (mean ± sd) | Time s (mean ± sd) |
|---|---|---|---|
| SimpleRNN | 67.59 ± 12.49 | 0.6826 ± 0.1323 | 8.1 ± 0.7 |
| LSTM | 83.33 ± 0.82 | 0.8246 ± 0.0148 | 3.5 ± 0.6 |
| Transformer | 83.12 ± 0.57 | 0.8274 ± 0.0164 | 19.3 ± 5.9 |

## Predictions for five unseen reviews

Five reviews from the official test reviews that were never used for training, validation or testing. Five reviews are an illustration, not an evaluation.

| # | Review excerpt (as the model sees it) | True | SimpleRNN | LSTM | Transformer |
|---|---|---|---|---|---|
| 1 | people at the time were very familiar with and could relate to as much as the anti <unk> <unk> the <unk> shocked ... | positive | negative (0.40) | negative (0.29) | positive (0.74) |
| 2 | <unk> to see a screening of this remarkable short film by <unk> leonard before its <unk> at the 2005 <unk> festival in ... | positive | positive (0.89) | positive (0.98) | positive (1.00) |
| 3 | to <unk> all the way to california to share <unk> they <unk> for someone to share the ride they get burns and ... | positive | negative (0.25) | negative (0.17) | positive (0.69) |
| 4 | <start> i haven't for a long time seen such a horrible film i hoped that at least adam sandler could be funny ... | negative | negative (0.26) | negative (0.10) | negative (0.01) |
| 5 | <start> it was so disjointed it seemed to jump from place to place and the thief was obvious it was a poor ... | negative | negative (0.08) | negative (0.06) | negative (0.01) |

## Attention heatmap

Review 19151 of the unseen pool (34 real tokens), true label positive, Transformer prediction positive (p = 1.00). The uniform share is 1/34 = 0.029. Normalised entropy of the received attention is 1.00 (1.00 would be perfectly uniform).

* actors: 0.030 (1.0 times uniform)
* jumping: 0.030 (1.0 times uniform)
* biggest: 0.029 (1.0 times uniform)
* start: 0.029 (1.0 times uniform)
* of: 0.029 (1.0 times uniform)

**Figure 4: attention heatmap and attention received per word**

![Figure 4: attention heatmap and attention received per word](results/fig4_attention_heatmap.png)

**Figure 5: attention of each head**

![Figure 5: attention of each head](results/fig5_attention_heads.png)

Attention weights show where the model looked and are not proof of why it decided. Colours show attention relative to the uniform share 1/n on a fixed scale, so a flat pattern looks flat.

## Part 1 discussion

On the shared test set the LSTM scored 82.2% accuracy (F1 0.811), ahead of the Transformer at 80.4% and the SimpleRNN at 78.0%. The lead over second place is 1.8 points, inside the rough ±2.4 point noise band, so it is not a reliable ranking.

Training took 13.4 s for the SimpleRNN, 3.5 s for the LSTM and 19.0 s for the Transformer, so the Transformer was slowest and the LSTM fastest. The parameter counts were 162,113, 168,353 and 172,417, dominated by the shared 160,000 embedding weights, so size does not explain the gaps.

The Transformer is within the noise band of the leader, so this run cannot separate them. Train minus validation accuracy gaps were 9.5 points for the SimpleRNN, 10.0 points for the LSTM and 8.9 points for the Transformer, the widest being the LSTM, which points to overfitting.

In the heatmap review the words receiving most attention were actors, jumping and biggest, at up to 1.0 times the uniform share. Attention was close to uniform, so few words stand out. Attention shows where the model looked, not proof of why it decided.

These are single seed runs. Across five other seeds the test accuracy had a standard deviation of up to 12.5 points, so smaller gaps deserve little weight.

## Part 2: Vision Transformer

| Metric | Value |
|---|---|
| Parameters | 105,546 |
| Epochs | 10 |
| Training time (s) | 56.1 |
| Train accuracy % | 89.45 |
| Validation accuracy % | 85.15 |
| Test accuracy % | 84.78 |
| Test macro F1 | 0.8479 |

**Figure 6: an image cut into 16 patches**

![Figure 6: an image cut into 16 patches](results/fig6_vit_patches.png)

**Figure 7: ViT training and validation curves**

![Figure 7: ViT training and validation curves](results/fig7_vit_curves.png)

**Figure 8: ViT confusion matrix**

![Figure 8: ViT confusion matrix](results/fig8_vit_confusion.png)

**Figure 9: ViT sample predictions (green correct, red wrong)**

![Figure 9: ViT sample predictions (green correct, red wrong)](results/fig9_vit_predictions.png)

The ViT, trained from scratch for 10 epochs, reached 84.8% test accuracy and a macro F1 of 0.848 with 105,546 parameters in 56 s. The easiest class was Sneaker at 98% correct. The hardest were Shirt at 58% correct, mostly mistaken for T shirt/top (19% of its images), and Pullover at 78% correct, mostly mistaken for Coat (10% of its images).

The train minus validation accuracy gap was 4.3 points, so overfitting is mild, and validation loss kept falling, so more epochs could still help. Attention over patches has no built in sense of locality, so a ViT must learn from data what a convolution assumes, and small ViTs trained from scratch on small datasets are not expected to beat well tuned CNNs. This notebook trains no CNN, so it makes no claim about how the two compare.

## Method notes

* **Same split as Assignment 2.** The seed 42 permutations are drawn in the same order, so the training, validation and test reviews are identical. The test set is evaluated once per model, after training, and never used to choose anything.
* **Fair comparison.** SimpleRNN and LSTM are retrained in the same notebook, so all three models share the same machine, seed and optimizer settings, and their training times are comparable.
* **Padding.** Keras pads at the front with id 0. The attention layer receives a key mask so that real words never attend to padding, and pooling averages over real tokens only.
* **Normalisation.** The text Transformer uses post norm as the handout specifies. The ViT uses the pre norm form of the original ViT.
* **Training time.** Wall clock time of `model.fit`, including the validation pass after every epoch, measured after one warm up. Read the times as belonging to the hardware used.
* **Train accuracy in the tables** is measured again on the finished model, because the value Keras reports during training is a running average over the epoch.
* **ViT.** Trained from scratch, with no augmentation and no CNN baseline, so no claim is made about how it compares with a convolutional network.

## Handout checklist

| Required item | Where |
|:--|:--|
| Same data and split, 120 tokens, embeddings of size 32, position embeddings, shapes displayed | Notebook Section 2 |
| Transformer with 4 heads, skip connections, layer norm, feed forward Dense(64) then Dense(32), masked pooling, sigmoid output | Notebook Section 3 |
| Test accuracy, F1, training time, parameter count | Part 1 results table |
| Training and validation accuracy graphs | Figure 1 |
| Predictions for five unseen reviews | Unseen reviews table |
| Attention heatmap and which words receive attention | Attention heatmap section |
| Comparison of the three models | Part 1 discussion |
| Basic ViT on Fashion MNIST with patches and embeddings, no pretrained model | Part 2 |
| Working notebook | `notebooks/Transformer_Sentiment_and_ViT.ipynb` |

## Repository layout

```
notebooks/Transformer_Sentiment_and_ViT.ipynb the full project, runs top to bottom
results/                                      tables and figures written by the notebook
build_readme.py                               rebuilds this README from the result files
```

## References

* Vaswani et al., "Attention Is All You Need", NeurIPS 2017.
* Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", ICLR 2021.
* Jain and Wallace, "Attention is not Explanation", NAACL 2019.
* Wiegreffe and Pinter, "Attention is not not Explanation", EMNLP 2019.
