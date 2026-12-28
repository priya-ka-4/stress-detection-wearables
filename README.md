# Stress Detection from Wearable Sensors

**90.6% accuracy detecting stress in people the model has never seen**, using heart, skin, breathing and motion signals from the WESAD dataset.

This project started as a class assignment that "failed", and the failure taught me more than the success did.

## Part 1: The class project (about 50% accuracy)

In my Machine Learning course I predicted High vs Low/Medium stress from a Kaggle lifestyle dataset (sleep hours, exercise level, work hours, screen time, age) with a Decision Tree and KNN. They scored about 50% accuracy.

When I came back to it, I asked a different question first: **can this data predict stress at all?** (`legacy/signal_check.py`)

- None of the 11 features differ between stress levels (Kruskal-Wallis and chi-square p-values all above 0.15).
- Random Forest and Gradient Boosting score no better than always guessing "not High" (66.6%), with ROC AUC 0.50 to 0.54.
- A permutation test gives p = 0.43: the labels carry no pattern the features can learn. The dataset appears to be randomly generated.

**Lesson:** no algorithm can fix data without signal. Check for signal and compare against a baseline before tuning models.

## Part 2: Rebuilt on real sensor data

[WESAD](https://archive.ics.uci.edu/dataset/465/wesad) (Schmidt et al., ICMI 2018) records 15 people wearing a chest sensor (ECG, EDA, respiration, temperature, EMG, accelerometer) and a wrist sensor (BVP, EDA, temperature, accelerometer) during baseline, a stress test (public speaking and mental arithmetic) and amusement.

**Task:** stress vs non-stress (baseline + amusement), on 60-second windows.

**Features (40):** heart rate and HRV (RMSSD, SDNN, pNN50) from ECG and wrist BVP; skin conductance level, slope and response count; breathing rate; skin temperature and slope; muscle activity; movement.

**Evaluation:** leave-one-subject-out. Each person is held out in turn, the model trains on the other 14, and is tested on the held-out person. The model never sees the test person's data, so the score reflects how it would do on a new user.

```mermaid
xychart-beta horizontal
    title "Accuracy on people the model never saw (%)"
    x-axis ["Majority baseline", "Decision tree", "KNN", "Logistic regression", "Random forest", "Extra trees", "Gradient boosting"]
    y-axis "Accuracy (%)" 50 --> 100
    bar [70.3, 77.9, 85.5, 87.3, 88.5, 90.6, 89.7]
```

| Model | Accuracy | Balanced acc. | F1 (stress) | ROC AUC |
|---|---|---|---|---|
| Majority baseline | 70.3% | 50.0% | 0.00 | 0.49 |
| Decision tree (depth 5) | 77.9% | 73.8% | 0.63 | 0.69 |
| KNN (k=5) | 85.5% | 81.1% | 0.74 | 0.87 |
| Logistic regression | 87.3% | 85.0% | 0.79 | 0.91 |
| Random forest | 88.5% | 85.8% | 0.80 | 0.95 |
| **Extra trees** | **90.6%** | **88.0%** | **0.84** | **0.96** |
| Gradient boosting | 89.7% | 88.2% | 0.83 | 0.95 |

### Personal calibration

People's resting heart rate and skin conductance differ a lot. If each person's features are standardized against their own recording (no labels used), accuracy rises to **about 96%** (KNN 96.5%, Extra trees 96.3%). This needs a recording of the new user before predicting, so I report it separately from the strict 90.6%.

### Limitations

- Only 15 people, all young graduate students, in a controlled lab.
- The stress test is a fixed protocol; real-world stress is messier.
- Accuracy varies by person (worst held-out person: 71% for Extra trees).

## Run it

```bash
pip install numpy pandas scipy scikit-learn matplotlib
# Download WESAD from the link above and unzip it (about 2.2 GB)
python src/features.py path/to/WESAD results/wesad_features.csv
python src/train.py results/wesad_features.csv results/wesad_loso_results.csv
```

The WESAD data is not included in this repo; it is licensed for non-commercial research use by its authors.

## Tech

Python, NumPy, Pandas, SciPy (signal filtering, peak detection), scikit-learn, Matplotlib.
