# 06 · MIDI Music Generation with an LSTM

## Objective
Train a character-level-style **LSTM language model over MIDI pitches** and sample new melodies from it.

## Approach
1. **Parse MIDI** with `pretty_midi`. Drum tracks and tracks with fewer than 100 notes are skipped, and (pitch, duration, velocity) tuples are extracted.
2. **Vocabulary**: unique pitches plus special tokens (PAD / EOS), mapped to indices.
3. **Dataset**: sliding windows of 64 notes, each predicting the next-note sequence.
4. **Model**: `Embedding(64) → 2-layer LSTM(256, dropout 0.3) → Linear(vocab)`.
5. **Training**: Adam (lr 1e-3), `ReduceLROnPlateau`, gradient clipping at 5.0, and loss/perplexity curves. Runs for 50 epochs on GPU or 10 on CPU.
6. **Generation**: autoregressive sampling with temperature and top-k (k = 10) at T ∈ {0.7, 1.0, 1.3}. Durations and velocities are borrowed from the corpus, and the result is written to `.mid` files and plotted as a piano roll.

## Notes
- The notebook is written for **Google Colab** (T4 GPU) and uses `google.colab.files` to upload MIDI files and download the results.
- The notebook is saved **without outputs**, so no training metrics are reported here.
- The original file had one stray trailing character after the JSON document, which made it unreadable. This copy has been repaired and validated with `nbformat`; no cell content was changed.

## Data
No dataset is bundled. Any collection of `.mid` / `.midi` files works, for example the [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/) or [MAESTRO](https://magenta.tensorflow.org/datasets/maestro).

## How to run
Open `midi_lstm_music_generation.ipynb` in Google Colab, select a GPU runtime, run all cells and upload your MIDI files when prompted.
