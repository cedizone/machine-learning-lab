"""Neural network from scratch: backpropagation with NumPy and no ML framework.

Learns to separate two spirals, which no straight line can do. A numerical
check confirms that the hand-written gradients are right.
Usage: python neural_net_from_scratch.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


class Network:
    def __init__(self, sizes, rng):
        self.w = [rng.normal(0, np.sqrt(1 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, x):
        self.a = [x]
        for w, b in zip(self.w[:-1], self.b[:-1]):
            self.a.append(np.tanh(self.a[-1] @ w + b))
        z = self.a[-1] @ self.w[-1] + self.b[-1]
        return 1 / (1 + np.exp(-z[:, 0]))

    def loss(self, x, y):
        p = np.clip(self.forward(x), 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def gradients(self, x, y):
        delta = ((self.forward(x) - y) / len(y))[:, None]
        gw, gb = [], []
        for i in reversed(range(len(self.w))):
            gw.insert(0, self.a[i].T @ delta)
            gb.insert(0, delta.sum(0))
            delta = delta @ self.w[i].T * (1 - self.a[i] ** 2)
        return gw, gb


def spirals(n, rng):
    t = np.sqrt(rng.random(n)) * 3 * np.pi
    arm = rng.integers(0, 2, n)
    x = np.c_[t * np.cos(t + arm * np.pi), t * np.sin(t + arm * np.pi)] / 9
    return x + rng.normal(0, 0.03, x.shape), arm


def check_gradients(net, x, y, h=1e-6):
    analytic = net.gradients(x, y)[0][0][0, 0]
    net.w[0][0, 0] += h
    up = net.loss(x, y)
    net.w[0][0, 0] -= 2 * h
    down = net.loss(x, y)
    net.w[0][0, 0] += h
    assert abs(analytic - (up - down) / (2 * h)) < 1e-6


def main():
    rng = np.random.default_rng(0)
    x, y = spirals(1000, rng)
    x_test, y_test = spirals(500, rng)
    net = Network([2, 32, 32, 1], rng)
    check_gradients(net, x, y)
    params = net.w + net.b
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    for step in range(1, 3001):  # Adam optimizer
        gw, gb = net.gradients(x, y)
        for p, g, mi, vi in zip(params, gw + gb, m, v):
            mi += 0.1 * (g - mi)
            vi += 0.001 * (g * g - vi)
            p -= 0.01 * (mi / (1 - 0.9 ** step)) / (np.sqrt(vi / (1 - 0.999 ** step)) + 1e-8)
        if step % 1000 == 0:
            print(f"step {step}: loss {net.loss(x, y):.4f}")
    print(f"correct on 500 new points: {np.mean((net.forward(x_test) > 0.5) == y_test):.1%}")

    g = np.linspace(-1.3, 1.3, 250)
    xx, yy = np.meshgrid(g, g)
    plt.figure(figsize=(10, 5.6))
    plt.contourf(xx, yy, net.forward(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape), 20, cmap="RdBu", alpha=0.7)
    plt.scatter(*x_test.T, c=y_test, cmap="RdBu", s=12, edgecolors="black", linewidths=0.3)
    plt.title("What the network learned, with points it had not seen")
    plt.tight_layout()
    plt.savefig("neural_net_from_scratch.png", dpi=120)


if __name__ == "__main__":
    main()
