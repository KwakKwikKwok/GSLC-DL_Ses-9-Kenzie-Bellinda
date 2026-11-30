# Forecasting Daily Bus Ridership in Madrid with LSTM

A time-series forecasting project that uses a **Long Short-Term Memory (LSTM)** neural network to predict the total number of daily passengers on EMT Madrid city buses.

- **Notebook:** [`LSTM_EMT_Madrid.ipynb`](LSTM_EMT_Madrid.ipynb) (code comments and explanations are in Indonesian)
- **Tools:** Python, Jupyter Notebook in Visual Studio Code, Pandas, NumPy, Matplotlib, scikit-learn, TensorFlow / Keras

---

## Table of Contents
1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)

---

## 1. Introduction

### What is an RNN?
A **Recurrent Neural Network (RNN)** is a neural network designed for **sequential data** such as text, audio, or time series. Unlike a normal feed-forward network, an RNN has a loop: the output of one step (the *hidden state*) is passed into the next step. This gives the network a kind of "memory" of what it has seen before.

The weakness of a simple RNN is the **vanishing gradient problem**. When the sequence is long, the gradient becomes very small during training, so the network forgets information from far in the past.

### What is an LSTM?
**LSTM (Long Short-Term Memory)** is a special type of RNN that solves this problem. Each LSTM cell has a **cell state** (long-term memory) and three **gates** that control the flow of information:

| Gate | Function |
|---|---|
| **Forget gate** | Decides which old information to throw away |
| **Input gate** | Decides which new information to store |
| **Output gate** | Decides what to output as the hidden state |

Because of these gates, an LSTM can remember useful patterns over longer sequences, which makes it a popular choice for time-series forecasting.

### Project goal
Build a simple LSTM model that looks at the **last 7 days** of total bus passengers and predicts the **next day's** total.

---

## 2. Case Description

**EMT Madrid** (Empresa Municipal de Transportes) operates the public city bus network of Madrid, Spain, with more than 250 bus lines.

Knowing how many passengers will travel in the coming days helps a transport operator to:
- plan how many buses and drivers are needed each day,
- add extra service on busy days and reduce it on quiet days,
- anticipate changes in demand (weekends, holidays, summer).

**Problem statement:** Given the daily passenger totals of the previous 7 days, predict the total number of EMT Madrid bus passengers for the next day.

This is a **univariate time-series regression** problem:
- **Input (X):** passenger totals of days *t-7 … t-1*
- **Output (y):** passenger total of day *t*

---

## 3. Data Description

### Source
- **Publisher:** EMT Madrid Open Data portal (`datos.emtmadrid.es`)
- **Dataset:** Ridership by line and time band (*Demanda por línea y franja horaria*)
- **File used:** `2026demdialineafranjaanual.csv` (≈ 23 MB, not included in this repository; download it from the EMT Madrid open data portal)

### Structure
| Property | Value |
|---|---|
| Rows | 1,026,041 |
| Columns | 4 |
| Period | 1 January 2026 – 30 September 2026 (273 days) |
| Bus lines | 254 |
| Separator | `;` |

| Column | Type | Description | Example |
|---|---|---|---|
| `Fecha` | date | Date | `2026-01-01` |
| `Linea` | text | Bus line number (kept as text to keep leading zeros) | `001` |
| `Franja` | text | Time band: `H00`–`H23` = hour of the day, `M00`–`M07` = night buses (*madrugada*) | `H07` |
| `TotalViajeros` | integer | Number of passengers | `17` |

Sample rows:

```
Fecha;Linea;Franja;TotalViajeros
2026-01-01;001;H07;17
2026-01-01;001;H08;21
2026-01-01;001;H09;26
```

### Daily total (the series used for the model)
All lines and time bands are summed per date, giving **273 data points**.

| Statistic | Value |
|---|---|
| Mean passengers per day | ≈ 1,330,000 |
| Average weekday (Mon–Fri) | ≈ 1,540,000 |
| Average weekend (Sat–Sun) | ≈ 804,000 |
| Lowest day | 329,391 (1 January, New Year's Day) |
| Highest day | 1,847,672 (30 April) |
| Total in the period | ≈ 363 million passengers |

### Exploratory analysis

**Passengers by time band.** Demand starts around 06:00, has a morning peak at 08:00, and stays high from 13:00 until 18:00. It drops quickly after 21:00. Night buses (`M00`–`M07`) carry very few passengers.

![Average passengers per day by time band](images/01_passengers_by_time_band.png)

**Busiest lines.** Line **034** is the busiest (≈ 7.6 million passengers), followed by lines 070, 027, 069 and 068.

![Top 10 busiest bus lines](images/02_top10_lines.png)

**Daily time series.** The series shows:
- a strong **weekly pattern**: weekdays carry about twice as many passengers as weekends,
- dips on public holidays (e.g. New Year's Day, and Easter week at the end of March / beginning of April),
- a clear **summer drop** that starts at the end of June, continues through July and especially **August**, the main holiday month in Madrid (August averages ≈ 919,000 passengers/day versus ≈ 1.44 million in September),
- recovery to normal levels in September.

![Daily total passengers](images/03_daily_series.png)

---

## 4. Performance Analysis

### Experimental setup
| Setting | Value |
|---|---|
| Train / test split | 80% / 20%, in time order (no shuffling) |
| Training period | 1 January – 6 August 2026 (218 days) |
| Test period | 7 August – 30 September 2026 (55 days) |
| Window size | 7 days |
| Training samples / test samples | 211 / 55 |
| Scaling | Min-Max (0–1), fitted on the training data only |
| Model | LSTM (50 units) → Dense (1) |
| Parameters | 10,451 |
| Optimizer / loss | Adam / Mean Squared Error |
| Epochs / batch size | 100 / 16, with 10% of training data used for validation |

### Training loss
The training loss drops quickly in the first epochs (from 0.33 to about 0.07) and then slowly settles around **0.018**. The validation loss stays between about 0.02 and 0.05. The two curves stay close together, so the model is **not heavily overfitting**.

![Training and validation loss](images/04_training_loss.png)

### Test results
| Metric | Value | Meaning |
|---|---|---|
| **RMSE** | 357,157 passengers | Typical size of the error, with big errors weighted more |
| **MAE** | 271,555 passengers | Average absolute error per day |
| **MAPE** | 31.50% | Average error as a percentage of the actual value |

![Actual vs predicted](images/05_actual_vs_predicted.png)

### Discussion
1. **The model learned the weekly pattern.** The predicted line (orange) goes up on weekdays and down on weekends, just like the actual data.
2. **August is the main source of error.** In August the model predicts around 1.3–1.5 million passengers per day, but the actual values are only 0.6–1.0 million. The training data (January – early August) never contains a full holiday month, so the model had no way to learn this seasonal drop. It keeps predicting "normal" levels from its 7-day memory.
3. **September is predicted well.** When ridership returns to normal in September, the predictions follow the actual values closely, including the weekday/weekend shape.
4. **Why the MAPE is high.** About half of the test period falls in the unusual August holiday period, which inflates the error. The number reflects a limitation of the data (less than one year of history) more than a failure of the LSTM itself.

### Limitations and possible improvements
- **More history:** with several years of data, the model could learn yearly patterns such as the August drop.
- **Extra features:** day of the week, public-holiday flag, or month as additional inputs (multivariate LSTM).
- **Tuning:** try other window sizes (e.g. 14 days), more LSTM units, stacked LSTM layers, or early stopping.
- **Comparison:** compare against a `SimpleRNN` or a simple baseline such as "same day last week".

---

## 5. Coding

The full code is in [`LSTM_EMT_Madrid.ipynb`](LSTM_EMT_Madrid.ipynb). The main steps are explained below.

### How to run (Visual Studio Code)
1. Install [Python](https://www.python.org/) and [Visual Studio Code](https://code.visualstudio.com/) with the **Python** and **Jupyter** extensions.
2. Clone or download this repository and open the folder in VS Code.
3. Download `2026demdialineafranjaanual.csv` from the EMT Madrid open data portal and put it in a folder named `Dataset` next to the notebook.
4. Install the libraries from the VS Code terminal:
   ```
   pip install -r requirements.txt
   ```
5. Open `LSTM_EMT_Madrid.ipynb`, click **Select Kernel** (top right) and choose your Python installation.
6. Click **Run All**.

### Step 1: Load the data
```python
NAMA_FILE = 'Dataset/2026demdialineafranjaanual.csv'


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense

df = pd.read_csv(NAMA_FILE, sep=';', dtype={'Linea': str})
df['Fecha'] = pd.to_datetime(df['Fecha'])
```
The file uses `;` as separator. `Linea` is read as text so that line numbers like `001` keep their leading zeros.

### Step 2: Build the daily time series
```python
series = df.groupby('Fecha')['TotalViajeros'].sum().sort_index()
```
All bus lines and time bands are added together, giving one value per day (273 values).

### Step 3: Split, scale and create windows
```python
WINDOW = 7

nilai = series.values.reshape(-1, 1).astype('float32')
n_train = int(len(nilai) * 0.8)

scaler = MinMaxScaler()
scaler.fit(nilai[:n_train])          # fit on training data only
skala = scaler.transform(nilai)

def buat_window(data, w):
    X, y = [], []
    for i in range(w, len(data)):
        X.append(data[i - w:i])   # previous 7 days
        y.append(data[i])         # today (target)
    return np.array(X), np.array(y)

X, y = buat_window(skala, WINDOW)
split = n_train - WINDOW
X_train, y_train = X[:split], y[:split]
X_test,  y_test  = X[split:], y[split:]
```
- The data is **not shuffled**, because the order of time matters.
- The scaler is fitted **only on training data** so no information from the test period leaks into training.
- Each sample has shape `(7, 1)`: 7 time steps with 1 feature. This is the 3D shape `(samples, timesteps, features)` that Keras LSTM layers expect.

### Step 4: Build and train the LSTM
```python
model = Sequential([
    Input(shape=(WINDOW, 1)),
    LSTM(50),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')

history = model.fit(X_train, y_train, epochs=100, batch_size=16,
                    validation_split=0.1, verbose=1)
```
- `LSTM(50)`: one LSTM layer with 50 memory units that reads the 7-day sequence.
- `Dense(1)`: outputs one number, the predicted (scaled) passenger count.

Model summary:
```
Layer (type)        Output Shape     Param #
lstm (LSTM)         (None, 50)        10,400
dense (Dense)       (None, 1)             51
Total params: 10,451
```

### Step 5: Evaluate
```python
pred = scaler.inverse_transform(model.predict(X_test))
aktual = scaler.inverse_transform(y_test)

rmse = np.sqrt(mean_squared_error(aktual, pred))
mae  = mean_absolute_error(aktual, pred)
mape = mean_absolute_percentage_error(aktual, pred) * 100
```
Predictions are converted back to real passenger numbers with `inverse_transform` before the error metrics are calculated.

### Trying a simple RNN instead
To compare with a basic RNN, replace the LSTM layer:
```python
from tensorflow.keras.layers import SimpleRNN

model = Sequential([
    Input(shape=(WINDOW, 1)),
    SimpleRNN(50),
    Dense(1)
])
```

---

## Repository structure
```
emt-madrid-lstm/
├── README.md                 # this documentation
├── LSTM_EMT_Madrid.ipynb     # notebook with code and outputs
├── requirements.txt          # Python libraries needed
├── Dataset/                  # put the CSV here (not uploaded to GitHub)
└── images/                   # charts used in this README
    ├── 01_passengers_by_time_band.png
    ├── 02_top10_lines.png
    ├── 03_daily_series.png
    ├── 04_training_loss.png
    └── 05_actual_vs_predicted.png
```

## Data credit
Data: EMT Madrid Open Data portal (`datos.emtmadrid.es`). Used for educational purposes.
