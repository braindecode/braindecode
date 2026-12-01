import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from braindecode.visualization.confusion_matrices import plot_confusion_matrix


def test_plot_confusion_matrix_float_and_int_counts():
    # a fold mean is a float matrix; integer counts print without a decimal point
    mean = np.array([[2.5, 1.0], [0.5, 3.0]])
    fig = plot_confusion_matrix(mean, class_names=["a", "b"])
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert "2.5\n" in texts and "3\n" in texts
    plt.close(fig)
    fig = plot_confusion_matrix(np.array([[2, 1], [0, 3]]), class_names=["a", "b"])
    assert "2\n" in [t.get_text() for t in fig.axes[0].texts]
    plt.close(fig)
    # Seven-digit counts stay exact (no scientific notation)
    fig = plot_confusion_matrix(
        np.array([[1234567, 1], [0, 3]]), class_names=["a", "b"]
    )
    assert "1234567\n" in [t.get_text() for t in fig.axes[0].texts]
    plt.close(fig)
