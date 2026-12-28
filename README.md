# Stress Detection from Wearable Sensors

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Accuracy](https://img.shields.io/badge/accuracy%20on%20new%20people-90.6%25-2ea44f)
![Dataset](https://img.shields.io/badge/data-WESAD%20(15%20people)-blue)

> **Can a smartwatch and a chest strap tell when you're stressed?**
> Yes. This model detects stress with **90.6% accuracy on people it has never seen**, using heart rate, sweat, breathing, skin temperature and movement.

It started as a class project that got stuck near 50%. Finding out *why* turned out to be the most useful part.

---

## The story in one picture

```mermaid
flowchart LR
    A["Class project<br/>Lifestyle survey data<br/>Decision Tree + KNN<br/><b>~50% accuracy</b>"] --> B{"Why so low?"}
    B --> C["Tested the data itself<br/>No feature is linked to stress<br/>Permutation test p = 0.43<br/><b>No signal to learn</b>"]
    C --> D["Switched to real body signals<br/>WESAD wearable study<br/>40 sensor features"]
    D --> E["<b>90.6% accuracy</b><br/>on people the model<br/>never saw"]
    style A fill:#fde2e1,stroke:#d73a49
    style C fill:#fff5cc,stroke:#b08800
    style E fill:#dcffe4,stroke:#2ea44f
```

---

## Part 1: Why the class project was stuck at 50%

In my Machine Learning course I tried to predict **High vs Low/Medium stress** from a Kaggle lifestyle survey: sleep hours, exercise level, work hours, screen time and age. A Decision Tree and KNN both scored about 50%.

Instead of trying more algorithms, I asked a simpler question first: **is there anything here to learn?** ([`legacy/signal_check.py`](legacy/signal_check.py))

| Check | What it asks | Result |
|---|---|---|
| Statistical tests | Do stressed people sleep, work or exercise differently? | No. All 11 features have p > 0.15 |
| Stronger models | Can Random Forest or Gradient Boosting do better? | No. ROC AUC 0.50 to 0.54, the same as guessing |
| Permutation test | Does the model beat shuffled labels? | No. p = 0.43 |

**Takeaway:** the dataset appears to be randomly generated, so no algorithm could have learned from it. *Check for signal and compare against a simple baseline before tuning models.*

---

## Part 2: Rebuilding on real body signals

[**WESAD**](https://archive.ics.uci.edu/dataset/465/wesad) (Schmidt et al., ICMI 2018) is a published lab study. **15 people** wore a chest sensor and a wrist sensor while they relaxed, went through a stress test (public speaking and mental arithmetic) and watched funny videos.

### How it works

```mermaid
flowchart LR
    subgraph S["Sensors"]
        C["Chest strap<br/>ECG, sweat, breathing,<br/>temperature, muscle, motion"]
        W["Wristband<br/>pulse, sweat,<br/>temperature, motion"]
    end
    S --> F["Filter signals<br/>and cut into<br/>60-second windows"]
    F --> X["Extract 40 features<br/>heart rate, HRV,<br/>sweat responses,<br/>breathing rate"]
    X --> M["Train models<br/>Extra Trees,<br/>Gradient Boosting, ..."]
    M --> P{"Stressed<br/>or not?"}
```

### What changes in the body under stress

These are the median values across all windows:

| Signal | Calm | Stressed | What it means |
|---|---|---|---|
| Heart rate (chest ECG) | 76 bpm | **94 bpm** | Heart speeds up |
| Heart rate variability (RMSSD) | 0.09 s | **0.04 s** | Beats become more regular, a classic stress marker |
| Wrist skin conductance | 0.42 µS | **2.19 µS** | More sweating |
| Breathing rate | 16 / min | 14 / min | Breathing changes while speaking |

The model's most useful features were **heart rate, sweat responses at the wrist, pulse variability and movement**, which matches what physiology predicts.

### A fair test: the model never sees the test person

```mermaid
flowchart TB
    subgraph R["Repeated 15 times, once per person"]
        direction LR
        T["Train on 14 people"] --> Q["Test on the 1 person left out"]
    end
    R --> AVG["Average over all 15 people = <b>90.6%</b>"]
```

Many projects shuffle every data window into train and test, which lets a model memorize each person's heartbeat. Here every score is on a **brand-new person**, the way a real app would be used.

---

## Results

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2ea44f"}}}}%%
xychart-beta horizontal
    title "Accuracy on people the model never saw (%)"
    x-axis ["Always guess calm", "Decision tree", "KNN", "Logistic regression", "Random forest", "Gradient boosting", "Extra trees"]
    y-axis "Accuracy (%)" 50 --> 100
    bar [70.3, 77.9, 85.5, 87.3, 88.5, 89.7, 90.6]
```

| Model | Accuracy | Balanced acc. | F1 (stress) | ROC AUC |
|---|---|---|---|---|
| Always guess "calm" (baseline) | 70.3% | 50.0% | 0.00 | 0.49 |
| Decision tree (depth 5), *from the class project* | 77.9% | 73.8% | 0.63 | 0.69 |
| KNN (k=5), *from the class project* | 85.5% | 81.1% | 0.74 | 0.87 |
| Logistic regression | 87.3% | 85.0% | 0.79 | 0.91 |
| Random forest | 88.5% | 85.8% | 0.80 | 0.95 |
| Gradient boosting | 89.7% | 88.2% | 0.83 | 0.95 |
| **Extra trees** | **90.6%** | **88.0%** | **0.84** | **0.96** |

Only about 30% of the time is stress, so "always guess calm" already gets 70%. That's why the table also shows **balanced accuracy** and **F1**, which reward catching the stressful moments.

### How it does for each person

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2ea44f"}}}}%%
xychart-beta
    title "Extra Trees accuracy for each held-out person (%)"
    x-axis ["S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S13", "S14", "S15", "S16", "S17"]
    y-axis "Accuracy (%)" 50 --> 100
    bar [71.2, 82.1, 95.5, 98.6, 97.1, 91.2, 97.1, 89.7, 93.0, 94.3, 77.1, 87.1, 88.6, 100, 95.8]
```

9 of 15 people score 90% or higher. The hardest cases (S2, S13) are people whose body reacts less strongly to the stress test.

### Bonus: personal calibration reaches about 96%

Resting heart rate and sweat levels differ a lot between people. If each person's readings are compared to **their own normal levels** (no labels needed), accuracy rises to **about 96%** (KNN 96.5%, Extra trees 96.3%). A real app could do this by recording a few minutes of calm data first. I report it separately because it needs that extra recording.

---

## Limitations

- Only 15 people, all young graduate students, in a controlled lab.
- The stress test is a fixed lab protocol; everyday stress is messier.
- Accuracy varies by person (lowest: 71%).

## Run it yourself

```bash
pip install -r requirements.txt
# Download WESAD from the link above and unzip it (about 2.2 GB)
python src/features.py path/to/WESAD results/wesad_features.csv
python src/train.py results/wesad_features.csv results/wesad_loso_results.csv
```

| File | What it does |
|---|---|
| [`src/features.py`](src/features.py) | Filters the raw signals, finds heartbeats and sweat responses, builds 40 features per 60-second window |
| [`src/train.py`](src/train.py) | Trains 7 models with leave-one-person-out testing and saves the scores |
| [`results/wesad_loso_results.csv`](results/wesad_loso_results.csv) | All scores, with and without personal calibration |
| [`legacy/signal_check.py`](legacy/signal_check.py) | The tests that showed the original class dataset had no signal |

The WESAD data isn't included in this repo; its authors license it for non-commercial research.

## Tech

Python · NumPy · Pandas · SciPy (signal filtering, peak detection) · scikit-learn · Matplotlib
