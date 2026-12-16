# Recognising songs from hums and whistles

Which of 8 songs is someone humming or whistling? This project tests how far simple signals taken from the waveform can go, using nearest neighbours.

**Result:** 65.9% accuracy (110/167) on unseen participants, against 12.5% by chance.

## Data

800 recordings from the MLEnd Hums and Whistles II dataset (400 hums, 400 whistles). Participants were split roughly 50/30/20, giving 398 training, 235 validation and 167 test clips, with no participant in more than one split.

Each clip is loaded as mono at 8 kHz, trimmed of leading and trailing silence, cut or padded to 10 s and scaled to unit length.

## Results

| Representation | Validation accuracy |
|---|---|
| Circle features (r, θ) | 24–26% |
| Raw waveform | 18–23% |
| Loudness envelope | 52–57% |
| Loudness + pitch (w = 0.3) | about 62% |

## Method

### k-nearest neighbours with shift-tolerant similarity

The similarity between a query $q$ and a reference $x$ is the maximum cross-correlation over time shifts:

```math
S(q, x) = \max_{\tau} \sum_{n} q[n]\, x[n+\tau]
```

**Algorithm**

1. Compute $S(q, x)$ for every reference clip $x$.
2. Take the $k$ most similar clips.
3. Return the most common song label among them.

### 1. Raw waveform

The method above applied to all 80,000 samples.

![Raw waveform KNN accuracy and confusion matrix](images/raw_waveform_knn.png)

The same song looks very different from one person to another, which suggested comparing only the outline.

![Four participants performing Happy](images/happy_waveforms.png)

### 2. Loudness envelope

The signal is divided into frames $F_t$, and each frame is reduced to its mean absolute amplitude:

```math
e_t = \frac{1}{|F_t|} \sum_{n \in F_t} |x[n]|
```

The envelope is then mean-centred and scaled to unit length.

![Envelope confusion matrix](images/envelope_confusion.png)

Broad phrasing carries most of the information. Above about 10 values per second, finer timing adds little.

![Accuracy against envelope frame rate](images/frame_rate.png)

Aligning the clips reveals shared structure that is hidden beforehand. The random control shows that alignment can create a single peak by itself, so the repeated peaks and gaps are the better evidence.

![Unaligned envelopes](images/unaligned_envelopes.png)

![Aligned envelopes with random control](images/aligned_envelopes.png)

### 3. Circle features

With the envelope divided by its maximum (25 values per second), each moment is paired with the loudness 0.2 s later:

```math
(x_t, y_t) = (e_t,\; e_{t+5}), \qquad r_t = \sqrt{x_t^2 + y_t^2}, \qquad \theta_t = \arctan\frac{y_t}{x_t}
```

Here $\theta_t$ is set to $45^\circ$ when $r_t \le 0.05$. Each clip becomes a normalised $8 \times 8$ histogram of $(r, \theta)$, compared using Manhattan distance.

![One clip as points with quarter circles](images/circle_features.png)

These features beat chance but added no clear value to the envelope, possibly because the histogram discards the order of events.

### 4. Loudness and pitch

A rough pitch estimate comes from the zero-crossing rate $z_t$ of each frame:

```math
p_t = \log_2(z_t + 0.001) - \operatorname{median}(\log_2(z + 0.001))
```

The median is taken over frames louder than 10% of the clip's maximum, and quieter frames are set to zero. Loudness $\ell$ and pitch $p$ share one time shift:

```math
S(q, x) = \max_{\tau} \left[ (1-w)\, C_{\ell}(\tau) + w\, C_{p}(\tau) \right]
```

where $C(\tau)$ is the cross-correlation of the unit-length signals, $w = 0.3$ and $k = 21$.

![Effect of pitch weight](images/pitch_weight.png)

## Final test

Settings were fixed on validation before scoring the test set. Training and validation clips form the reference set.

![Test set confusion matrix](images/test_confusion.png)

Friend was recognised best (86%) and Happy worst (44%).

## New recordings

On 96 further recordings from three participants, with no training or tuning on them, the same model scored 54.2% (52/96). This evaluation is not part of the notebook.

## Limitations and future work

- The pitch estimate is crude, and only the first 10 s of each clip is used.
- Alignment handles shifts in time but not changes in speed. Dynamic time warping and a better pitch tracker are worth trying.
- Many variants were compared on one validation set, so those scores may be optimistic.

## Running it

```bash
pip install numpy pandas scipy matplotlib scikit-learn librosa jupyter
jupyter notebook MLProject.ipynb
```

The audio is not included. Put the dataset in `MLEndHWII_Sample_800/` next to the notebook.
