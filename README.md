# Machine Learning Lab

Five small machine learning projects. Each one is tested on data it has not seen, and the results are reported whether they are good or not.

## Projects

| Project | File | What it does |
|---|---|---|
| [Home Energy Predictor](#home-energy-predictor) | `energy_predictor.py` | How much energy will a home use? |
| [Rice Grain Classifier](#rice-grain-classifier) | `rice_grain_classifier.py` | Telling two kinds of rice apart |
| [Digit Recognizer](#digit-recognizer) | `digit_recognizer.py` | Reading handwritten numbers |
| [Neural Network from Scratch](#neural-network-from-scratch) | `neural_net_from_scratch.py` | A neural network with nothing hidden |
| [F1 Podium Predictor](#f1-podium-predictor) | `f1_podium_predictor.py` | Who will be on the podium? |

## Quick start

```
git clone https://github.com/cedizone/machine-learning-lab
cd machine-learning-lab
pip install -r requirements.txt
python digit_recognizer.py
```

Each script downloads its data if it needs any, prints its results and saves a chart.

## Results

| Project | Result | Compared with |
|---|---|---|
| Home Energy Predictor | 35.5 Wh typical error | 36.3 Wh for a simple hourly guess |
| Rice Grain Classifier | 93.1% correct | 57.6% for the most common variety |
| Digit Recognizer | 99.1% correct on 450 images | about 10% for guessing |
| Neural Network from Scratch | 500 of 500 new points | about 50% for guessing |
| F1 Podium Predictor | 71.6% of podium places | 68.6% for the first three on the grid |

---

## Home Energy Predictor

![Home Energy Predictor chart](energy_predictor.png)

### What it is

A model that estimates how much energy the appliances in a home will use in each ten-minute period.

### The problem it solves

If a home could predict its own energy use, it could move heavy jobs to cheaper hours and notice when something is wrong. This project tests how much can be predicted from very simple information.

### How it works

1. The data has 13,900 readings from one home in 2016.
2. The model uses four things: the hour, the minute, the day of the week and the energy used by the lights.
3. It learns from the first 80% of days and is tested on the last 20%, so it never sees the future.
4. It is compared with a simple guess: the usual amount for that hour.

### What you need

- **Language:** Python 3.10 or newer
- **Libraries:** scikit-learn, pandas, NumPy and Matplotlib, all listed in `requirements.txt`
- **Computer:** any laptop. No graphics card is needed.
- **Data:** downloaded by the script from my EnergyUseage repository

### Build it yourself

1. Clone the repository and run `pip install -r requirements.txt`.
2. Run `python energy_predictor.py`.
3. Compare the two errors that it prints, and open the chart it saves.
4. Add one new input at a time, such as the outdoor temperature. Keep it only if the error falls on the test days.

### Result

A typical error of 35.5 Wh, against 36.3 Wh for the simple guess. The gain is small, and I would rather say so than hide it.

### What I learned

My first version used every sensor and did much worse than the simple guess. Room temperatures drift with the seasons, so what the model learned in winter was wrong in spring.

---

## Rice Grain Classifier

![Rice Grain Classifier chart](rice_grain_classifier.png)

### What it is

A model that names the variety of a rice grain from seven measurements of its shape.

### The problem it solves

Rice varieties differ in price and in how they cook, but they look alike. Sorting by eye is slow and people disagree. Measurements from a photo can do it quickly, and in the same way every time.

### How it works

1. The data has 3,048 grains of two Turkish varieties, Cammeo and Osmancik.
2. Each grain has seven measurements, such as its area, perimeter and length.
3. The grains are split into five groups. Each group is tested once by a model that learned from the other four.
4. Two methods are compared: logistic regression, which is simple, and a random forest, which is more flexible.

### What you need

- **Language:** Python 3.10 or newer
- **Libraries:** scikit-learn, pandas, NumPy and Matplotlib, all listed in `requirements.txt`
- **Computer:** any laptop. No graphics card is needed.
- **Data:** downloaded by the script
- **To use real grains:** a camera, even light, a plain dark background, and OpenCV to measure the shapes

### Build it yourself

1. Clone the repository and run `pip install -r requirements.txt`.
2. Run `python rice_grain_classifier.py`.
3. Read the chart. It shows which variety is mistaken for the other, and how often.
4. Try removing one measurement at a time to see which ones matter.

### Result

93.1% correct with the simple model and 92.5% with the complex one. Always guessing the most common variety gives 57.6%.

### What I learned

The simpler model won. It is also faster and easier to explain, so it is the one I would use.

---

## Digit Recognizer

![Digit Recognizer chart](digit_recognizer.png)

### What it is

A model that reads handwritten digits from small images.

### The problem it solves

Banks, post offices and forms still contain handwriting. Typing it in by hand is slow. Reading single digits is the first step toward doing it automatically.

### How it works

1. Each picture is only 8 by 8 pixels, which gives the model 64 numbers.
2. A support vector machine learns the boundaries between the ten digits.
3. Two settings are chosen by testing combinations inside the training data only.
4. The final test uses 450 images that played no part in training or in choosing the settings.
5. The program then shows the images it got wrong.

### What you need

- **Language:** Python 3.10 or newer
- **Libraries:** scikit-learn, pandas, NumPy and Matplotlib, all listed in `requirements.txt`
- **Computer:** any laptop. No graphics card is needed.
- **Data:** it comes with scikit-learn, so there is nothing to download

### Build it yourself

1. Clone the repository and run `pip install -r requirements.txt`.
2. Run `python digit_recognizer.py`.
3. Open the chart and look at the mistakes. Could you read them?
4. For a harder test, try the MNIST data set, which has 70,000 larger images.
5. To read your own writing, scale the photo to 8 by 8 pixels, with dark ink as high values.

### Result

99.1% correct: 446 of 450. The four mistakes are unusual shapes.

### Limits

The images are clean, centered and small. Real handwriting would need more preparation and would score lower.

---

## Neural Network from Scratch

![Neural Network from Scratch chart](neural_net_from_scratch.png)

### What it is

A working neural network written with only NumPy, and without an AI framework.

### The problem it solves

Modern tools can train a network in three lines, which hides how it works. Writing each step by hand shows what is happening inside, and what can go wrong.

### How it works

1. The task is to separate two spirals that wrap around each other. No straight line can do it.
2. The network has two inputs, two hidden layers of 32 units and one output.
3. In the forward pass, the numbers flow through the layers and become a guess.
4. In the backward pass, calculus shows how much each weight added to the error. This is called backpropagation.
5. Each weight is changed a little, using the Adam method, and this is repeated 3,000 times.
6. Before training, a separate numerical check confirms that the calculus is right.

### What you need

- **Language:** Python 3.10 or newer
- **Libraries:** NumPy and Matplotlib
- **Computer:** any laptop. No graphics card is needed.
- **Helpful background:** basic algebra, and the idea of a slope

### Build it yourself

1. Clone the repository and run `pip install -r requirements.txt`.
2. Run `python neural_net_from_scratch.py`. It takes a few seconds.
3. Open the chart to see the shape that it learned.
4. Change `[2, 32, 32, 1]` to `[2, 4, 1]` and watch it struggle. A network needs enough units.
5. Put a mistake in the backward pass on purpose, and see the check catch it.

### Result

All 500 new points were classified correctly.

### What I learned

Always check the gradients. A network with a small mistake in its calculus may still learn, only badly, and that is very hard to notice.

---

## F1 Podium Predictor

![F1 Podium Predictor chart](f1_podium_predictor.png)

### What it is

A model that estimates each Formula 1 driver's chance of finishing in the top three.

### The problem it solves

Many predictions look good because they use information that nobody had before the race. This project uses only what was known at the start, and compares itself with the obvious guess.

### How it works

1. The model uses three facts: the starting position, the driver's podiums in the last five races, and the team's.
2. The averages leave out the current race. Including it would be cheating.
3. It learns from races between 2010 and 2022.
4. It is tested on the 34 races from 2023 and 2024 in the data.
5. The simple rival is to pick the first three on the grid.

### What you need

- **Language:** Python 3.10 or newer
- **Libraries:** scikit-learn, pandas, NumPy and Matplotlib, all listed in `requirements.txt`
- **Computer:** any laptop. No graphics card is needed.
- **Data:** race results from 1950 to 2024, downloaded by the script from my F1_world_championship repository

### Build it yourself

1. Clone the repository and run `pip install -r requirements.txt`.
2. Run `python f1_podium_predictor.py`.
3. Compare the last two lines. They show the model against the simple guess.
4. Try adding the driver's past results at the same circuit.

### Result

It picked 71.6% of the podium places, against 68.6% for the first three on the grid.

### What I learned

Starting position tells you most of the story. Everything else adds only a little.

---

More of my work: [ebenezermensah.com](https://ebenezermensah.com/projects/)
