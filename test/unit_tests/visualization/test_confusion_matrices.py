import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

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


@pytest.mark.parametrize(
    "confusion_mat, expected",
    [
        ([[8, 2], [1, 4]], [84.2, 72.7]),
        # the second class is never predicted
        ([[10, 0], [5, 0]], [80.0, 0.0]),
        # both classes are predicted, but never correctly
        ([[0, 10], [5, 0]], [0.0, 0.0]),
        # the second class has neither targets nor predictions
        ([[10, 0], [0, 0]], [100.0, 0.0]),
    ],
)
def test_plot_confusion_matrix_f1_score(confusion_mat, expected):
    fig = plot_confusion_matrix(np.array(confusion_mat), with_f1_score=True)
    texts = [t.get_text() for t in fig.axes[0].texts]
    f1_scores = [float(t.split("\n")[-1][:-5]) for t in texts if t.endswith("% (F)")]
    assert f1_scores == expected
    plt.close(fig)


# a ListedColormap, and two maps whose channels have functions or different steps
@pytest.mark.parametrize("name", ["viridis", "rainbow", "jet"])
def test_plot_confusion_matrix_colormap(name):
    colormap = matplotlib.colormaps[name]
    fig = plot_confusion_matrix(np.array([[8, 2], [1, 4]]), colormap=colormap)
    drawn = fig.axes[0].images[0].cmap
    # the figure blends the colors with 60% white
    values = np.linspace(0, 1, 5)
    expected = 0.4 * colormap(values)[:, :3] + 0.6
    np.testing.assert_allclose(drawn(values)[:, :3], expected)
    plt.close(fig)
