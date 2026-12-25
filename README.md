# Machine Learning Lab

Five small machine learning projects. Each one compares its model with a simple baseline or tests it on data it has not seen, and reports the result either way.

| Project | Result |
|---|---|
| `energy_predictor.py` | Typical error of 35.5 Wh, against 36.3 Wh for a simple hourly guess, so only a small gain |
| `rice_grain_classifier.py` | 93.1% correct on two rice varieties, against 57.6% for always guessing the most common |
| `digit_recognizer.py` | 99.1% correct on 450 handwritten digits |
| `neural_net_from_scratch.py` | Separates two spirals using only NumPy, with checked gradients |
| `f1_podium_predictor.py` | Picks 71.6% of podium places, against 68.6% for the first three on the grid |

```
pip install -r requirements.txt
python digit_recognizer.py
```

The data is downloaded from my other repositories when a script needs it. Each script prints its results and saves a chart.

Built with AI assistance (Claude).
