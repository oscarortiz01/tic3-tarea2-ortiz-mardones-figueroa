# Tabla Comparativa Final de los Seis Modelos (RF12)

| Modelo | F1 al azar (%) | F1 por sujeto media (%) | RPi 5 · Inferencia vivo (ms) | RPi 5 · Disco / RAM RSS | ESP32-S3 · Inferencia vivo (ms) | ESP32-S3 · Cadencia (s) | ESP32-S3 · Flash `.bin` / RAM scratch (Δheap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive Bayes** | 84.14 | 69.73 | 2.98 | 6.0 KB / 350.5 MB | 781.16 | 1.000 | 3.52 KB / 15.62 KB (60.9 KB) |
| **Random Forest** | 95.92 | 74.43 | 28.14 | 393.0 KB / 360.7 MB | 782.03 | 1.000 | 464.27 KB / 15.62 KB (61.1 KB) |
| **SVM** | 85.78 | 66.19 | 2.94 | 321.1 KB / 352.0 MB | 884.50 | 1.000 | 420.11 KB / 15.62 KB (61.1 KB) |
| **CNN sobre GAF** | 59.92 | 77.56 | 2.00 | 446.1 KB / 248.9 MB | 882.89 | 1.000 | 134.30 KB / 52.00 KB (99.0 KB) |
| **LSTM** | 58.60 | 40.13 | 2.44 | 62.6 KB / 249.0 MB | 846.20 | 0.999 | 6.76 KB / 4.69 KB (50.2 KB) |
| **CNN+LSTM** | 52.63 | 76.57 | 4.63 | 482.0 KB / 251.4 MB | 1716.77 | 1.723 | 143.41 KB / 52.00 KB (97.5 KB) |

- *Firmware ESP32-S3 base:* `831,5 KB` flash (`factory`), `126,8 KB` DIRAM estática (`38,0 %`), partición `model_slot` dedicada de `1.024 KB`.
