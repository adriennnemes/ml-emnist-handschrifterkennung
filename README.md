# Handschrifterkennung mit neuronalen Netzen (EMNIST Letters)

Klassifikation handgeschriebener Buchstaben (A–Z) und Vergleich klassischer Machine-Learning-Verfahren mit neuronalen Netzen.

Studienprojekt im Rahmen der Lehrveranstaltung *Machine Learning* (MSc Informatik – Data Science, FH Wiener Neustadt).

## Ziel

Für 26 Buchstabenklassen soll ermittelt werden, welches Modell handgeschriebene Buchstaben am zuverlässigsten erkennt – und vor allem, **warum**: Wo stoßen lineare Modelle an ihre Grenzen, was bringt ein Convolutional Neural Network gegenüber einem vollständig verbundenen Netz, und welche Buchstaben werden verwechselt?

## Datensatz

- **EMNIST Letters:** 88.800 Graustufenbilder mit 28 × 28 Pixeln (784 Merkmale pro Bild)
- 26 Klassen, nahezu gleich verteilt (Imbalance Ratio 1,03)
- Keine fehlenden Werte

Die Daten sind nicht im Repository enthalten (Dateigröße, von der Lehrveranstaltung bereitgestellt). Das ursprüngliche EMNIST-Datenset stammt vom NIST: [EMNIST Dataset](https://www.nist.gov/itl/products-and-services/emnist-dataset).

## Vorgehen

1. **Explorative Datenanalyse:** Sanity Check, Beispielbilder, Klassenverteilung
2. **Preprocessing:** Normalisierung (0–1), stratifizierter Split in Training (64 %), Validierung (16 %) und Test (20 %); Standardisierung nur für skalierungssensitive Modelle, angepasst ausschließlich auf den Trainingsdaten
3. **Modelle:**
   - Logistische Regression (multinomial / Softmax) – Baseline
   - Lineare Support Vector Machine (LinearSVC)
   - Random Forest (300 Bäume)
   - Dense Neural Network (256 → 128, Dropout)
   - Convolutional Neural Network (2 Convolution-Blöcke mit Max-Pooling, Dense-Schicht mit Dropout)
4. **Training der neuronalen Netze:** Adam, Early Stopping und Lernratenreduktion (ReduceLROnPlateau) auf Basis des Validierungsfehlers; ausgewertet wird jeweils das Modell der besten Epoche
5. **Evaluation:** Accuracy auf Trainings-, Validierungs- und Testdaten, Precision, Recall und F1 (gewichtet), Overfitting-Gap, 5-fache stratifizierte Kreuzvalidierung für Logistische Regression und Random Forest
6. **Fehleranalyse:** Confusion Matrix, häufig verwechselte Buchstabenpaare, Fehlerbeispiele

## Ergebnisse

| Modell | Train-Accuracy | Test-Accuracy | F1 (Test) | Overfitting-Gap |
|---|---|---|---|---|
| **CNN** | 0,960 | **0,931** | **0,930** | 0,030 |
| Dense Neural Network | 0,949 | 0,897 | 0,897 | 0,053 |
| Random Forest | 1,000 | 0,871 | 0,871 | 0,129 |
| Logistische Regression | 0,769 | 0,683 | 0,683 | 0,086 |
| LinearSVC | 0,733 | 0,672 | 0,668 | 0,061 |

Validierungs-Accuracy, Precision, Recall und Kreuzvalidierungswerte stehen im Notebook.

## Erkenntnisse

- **Die Modellarchitektur ist entscheidend:** Das CNN erzielt die besten Ergebnisse, weil Convolution-Filter lokale Bildstrukturen wie Kanten, Bögen und Kreuzungen erfassen. Das Dense Neural Network sieht dagegen nur einen flachen Vektor aus 784 Pixeln.
- **Lineare Modelle** erreichen knapp 70 % und stoßen bei Bilddaten an ihre Grenzen, da sie keine nichtlinearen und räumlichen Muster abbilden können.
- **Der Random Forest** lernt die Trainingsdaten vollständig (100 %), generalisiert aber deutlich schlechter – der größte Overfitting-Gap aller Modelle.
- **Early Stopping** beendete das Training des CNN nach 16 Epochen; verwendet wurde das Modell aus Epoche 11 mit dem niedrigsten Validierungsfehler.

### Häufigste Verwechslungen (CNN)

| Tatsächlich → Vorhergesagt | Anzahl |
|---|---|
| L → I | 207 |
| I → L | 90 |
| G → Q | 84 |
| Q → G | 40 |
| U → V | 27 |

Die Fehler betreffen vor allem Buchstaben, die sich in Handschrift stark ähneln – ein kleines „l“ und ein großes „I“ bestehen oft nur aus einem senkrechten Strich. Viele der falsch klassifizierten Bilder sind auch für Menschen kaum eindeutig lesbar.

## Mögliche Erweiterungen

- Systematisches Hyperparameter-Tuning (z. B. Anzahl der Filter, Dropout-Rate, Lernrate)
- Data Augmentation (leichte Rotation und Verschiebung der Bilder)
- Tiefere CNN-Architekturen

## Projektstruktur

```
├── config.py                                   # gemeinsame Konfiguration (Pfade, Random State)
├── README.md
└── projekt2/
    ├── emnist_buchstabenklassifikation.ipynb   # Notebook mit Analyse und Ergebnissen
    └── data/
        └── projekt2_train.csv                  # nicht im Repository enthalten
```

## Ausführen

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow
```

Den Datensatz unter `projekt2/data/projekt2_train.csv` ablegen und das Notebook im Ordner `projekt2` ausführen. Die Laufzeit beträgt je nach Rechner etwa 30–60 Minuten (vor allem Kreuzvalidierung und CNN-Training).

**Technologien:** Python · pandas · NumPy · scikit-learn · TensorFlow/Keras · Matplotlib · Seaborn
