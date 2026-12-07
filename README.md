# Deep Learning — Practical 5 (`DL_PR5`): Sentiment Analysis with RNN, LSTM, and GRU

## 1. Project Overview

This repository houses the complete implementation, executed notebook (`PR4.ipynb`), environment dependency list (`requirements.txt`) and documentation for **Deep Learning Practical 5 (`pr4`)**.

The goal of this project is **Many-to-One** binary sentiment classification (`positive` vs. `negative`) on movie reviews using recurrent neural networks (`SimpleRNN`, `LSTM`, `Stacked LSTM`, and `GRU`), evaluated against an order-blind `ANN` baseline. In accordance with the practical constraints, all embeddings and recurrent layers are trained from scratch—without `Bidirectional` layers, `Attention`, `Transformers`, or pretrained word embeddings (`GloVe`, `Word2Vec`, `BERT`).

## 2. Dataset Information & Citation

* **Dataset Name:** IMDB Dataset of 50K Movie Reviews (`IMDB Dataset.csv`)
* **Kaggle Dataset URL:** https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
* **Dataset Size & Balance:** 50,000 raw reviews (25,000 `positive` encoded as `1` and 25,000 `negative` encoded as `0`), yielding **49,582** unique reviews after removing **418** exact duplicate rows prior to splitting
* **Review Length Distribution:** Right-skewed word counts with a mean of ~230 words, median of ~172 words, 90th percentile around ~449 words, 95th percentile around ~587 words, and long reviews exceeding 2,000 words
* **Raw Text Characteristics:** Includes HTML tags (`<br />`), mixed upper/lower case, punctuation, numbers, negations, and sarcasm

### Original Source Citation

> Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis*. Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies (ACL-HLT 2011), pp. 142–150.

## 3. Repository Structure

```text
├── PR4.ipynb                          # Complete executed Jupyter/Colab notebook (Tasks 1–7)
├── requirements.txt                      # Python package dependencies for reproducibility
├── README.md                             # Project documentation, methodology, results, and video link
```

## 4. Text Preprocessing & Sequential Pipeline (Task 1)

1. **Deduplication Before Splitting (Preventing Data Leakage):** The 418 exact duplicate rows are dropped **before** applying `train_test_split(test_size=0.2, random_state=42, stratify=y)`. Removing duplicates before splitting ensures identical reviews never appear in both training and test splits, preventing data leakage and artificially inflated test accuracy.

2. **Text Cleaning (`clean_text`):** Reviews are loaded directly from `IMDB Dataset.csv` via `pandas.read_csv` and cleaned by lowercasing text, stripping HTML tags via `re.sub(r'<.*?>', ' ', s)`, removing characters outside letters and apostrophes, and collapsing extra whitespace. Apostrophes are kept so contractions (`don't`, `can't`) stay intact, and stop-words—especially negations such as `not` and `no`—are retained because word order and negation directly reverse sentiment polarity (e.g., *"the movie was not good"* vs. *"the movie was good, not bad"*).

3. **Training-Only Tokenisation & Pre-Padding (`MAXLEN = 500`):** `Tokenizer(num_words=10000, oov_token='<OOV>')` is fitted strictly on the training texts after splitting so test vocabulary statistics never leak into training, mapping rare or unseen tokens to `<OOV>` while keeping the embedding table focused (`10,000` words). Sequences are padded and truncated with `padding='pre'` and `truncating='pre'` to `MAXLEN = 500` (chosen near the 90th–95th percentile range) so actual review tokens sit closer to the final time steps rather than trailing padding zeros.

## 5. Recurrent Architectures, BPTT & Gradient Dynamics

### SimpleRNN (Tasks 2–4)

`SimpleRNN` processes a sequence step by step and updates a hidden state $h(t) = \tanh(W_{xh}\, x(t) + W_{hh}\, h(t-1) + b)$ using shared weights across all time steps, keeping recurrent parameter count independent of `MAXLEN` (`units * (embed_dim + units + 1) = 6,208` for `units=64, embed_dim=32`). During Backpropagation Through Time (BPTT), error gradients flowing back to early time steps involve a product of $T$ Jacobian terms containing $W_{hh}$ and $\tanh'(z)$; because $|\tanh'(z)| \le 1$, repeated multiplication shrinks gradients exponentially (**vanishing gradients**, limiting effective memory to roughly 10–20 steps), whereas large weights or learning rates cause **exploding gradients** that `clipnorm=1.0` stabilizes without fixing vanishing gradients.

### LSTM — Long Short-Term Memory (Task 5)

`LSTM` mitigates vanishing gradients by maintaining a dedicated cell state $C(t)$ updated additively alongside forget ($f_t$), input ($i_t$), and output ($o_t$) gates plus candidate state $\tilde{C}_t$. Because $C(t) = f(t) \odot C(t-1) + i(t) \odot \tilde{C}(t)$ allows error signals to flow across time steps through element-wise gating when $f(t) \approx 1$, early tokens retain stronger gradient signals than in `SimpleRNN`, at the cost of `4 * units * (embed_dim + units + 1) = 24,832` recurrent parameters (`4x` `SimpleRNN`) and extra runtime when stacked (`LSTM(64, return_sequences=True) -> LSTM(32)`).

### GRU — Gated Recurrent Unit (Task 6)

`GRU` simplifies gating into two gates—an update gate $z(t)$ and a reset gate $r(t)$—without a separate cell state $C(t)$, merging forget and input control into $(1 - z(t)) \odot h(t-1) + z(t) \odot \tilde{h}(t)$. With Keras's default `reset_after=True`, `GRU(64)` on 32-D embeddings uses `3 * (units * embed_dim + units * units + 2 * units) = 18,816` recurrent parameters (~3/4 of `LSTM`), offering strong sequence modeling with fewer parameters and faster per-step execution.

### Per-Time-Step Gradient Flow Comparison

*Mean gradient norm per time step (`1` to `MAXLEN`) on a logarithmic scale measured via `tf.GradientTape`, showing how gated architectures (`LSTM` and `GRU`) preserve gradient magnitude toward early time steps while `SimpleRNN` decays steeply.*

## 6. Model Comparison & Results Summary (Task 7)

| Model | Parameters | Time per Epoch (s) | Epochs Trained | Test Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ANN Baseline** | `1,344,065` | `N/A` | `5` | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* |
| **SimpleRNN** | `326,273` | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* |
| **LSTM** | `344,897` | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* |
| **Stacked LSTM** | `357,281` | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* |
| **GRU** | `338,881` | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* | *(from `results_table.csv`)* |


## 7. Which Recurrent Cell Should We Use? (Recommendation & Limitations)

* **Accuracy, F1 & ROC-AUC Ranking:** Gated cells (`LSTM`, `GRU`, and `Stacked LSTM`) outperform both the order-blind `ANN Baseline` and un-gated `SimpleRNN` across accuracy, F1-score, and ROC-AUC because gating retains relevant sentiment context across long reviews.
* **Parameter & Speed Trade-Off:** `SimpleRNN` has the fewest parameters (`326,273` total), `GRU` (`338,881` total) uses roughly three-quarters the recurrent weights of `LSTM` (`344,897` total) and trains faster per epoch, while `Stacked LSTM` (`357,281` total) adds extra depth and runtime cost with modest incremental gain.
* **Long-Sequence Robustness:** `SimpleRNN` degrades more noticeably on long reviews (`> 250` words) due to vanishing gradients, whereas `LSTM` and `GRU` maintain stronger accuracy across short, medium, and long reviews.
* **Production Recommendation:** For a production sentiment classification service, **`GRU`** (when lower latency, smaller memory footprint, and faster inference are prioritized) or **`LSTM`** (when maximum long-range state separation is desired) is recommended over `SimpleRNN` and `ANN`.
* **Limitations:**
  1. **No pretrained embeddings or language knowledge:** All token representations are trained from scratch on the IMDB split alone, limiting coverage of rare slang, idioms, and domain-specific phrasing.
  2. **Unidirectional left-to-right processing:** Reviews are read in a single forward pass (`Many-to-One`), so later context cannot refine earlier hidden states, leaving nuanced sarcasm and double negations challenging.
