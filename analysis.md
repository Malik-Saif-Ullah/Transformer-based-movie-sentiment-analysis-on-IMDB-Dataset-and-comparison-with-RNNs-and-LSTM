On the shared test set the LSTM scored 82.2% accuracy (F1 0.811), ahead of the Transformer at 80.4% and the SimpleRNN at 78.0%. The lead over second place is 1.8 points, inside the rough ±2.4 point noise band, so it is not a reliable ranking.

Training took 13.4 s for the SimpleRNN, 3.5 s for the LSTM and 19.0 s for the Transformer, so the Transformer was slowest and the LSTM fastest. The parameter counts were 162,113, 168,353 and 172,417, dominated by the shared 160,000 embedding weights, so size does not explain the gaps.

The Transformer is within the noise band of the leader, so this run cannot separate them. Train minus validation accuracy gaps were 9.5 points for the SimpleRNN, 10.0 points for the LSTM and 8.9 points for the Transformer, the widest being the LSTM, which points to overfitting.

In the heatmap review the words receiving most attention were actors, jumping and biggest, at up to 1.0 times the uniform share. Attention was close to uniform, so few words stand out. Attention shows where the model looked, not proof of why it decided.

These are single seed runs. Across five other seeds the test accuracy had a standard deviation of up to 12.5 points, so smaller gaps deserve little weight.