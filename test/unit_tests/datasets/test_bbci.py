# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)

from unittest.mock import MagicMock

import h5py
import numpy as np
import pytest

from braindecode.datasets.bbci import BBCIDataset


def test_determine_sensors():
    # Create a mock BBCIDataset object
    bbci_dataset = BBCIDataset('mock_file')

    # Mock the get_all_sensors method to return 64 sensor names
    bbci_dataset.get_all_sensors = MagicMock(return_value=['ch'+str(i) for i in range(64)])

    # Call the _determine_sensors method
    chan_inds, sensor_names = bbci_dataset._determine_sensors()

    # Check if the output has the correct length
    assert len(chan_inds) == 64
    assert len(sensor_names) == 64


@pytest.mark.parametrize(
    "class_names, check_class_names, event_codes",
    [
        (["A", "B", "C", "D"], False, [1, 2, 3]),
        (["A", "B", "C", "D"], True, [1, 2, 3]),
        (["Rest", "Feet", "Left Hand", "Right Hand"], True, [3, 4, 2]),
    ],
)
def test_load_markers(tmp_path, class_names, check_class_names, event_codes):
    path = tmp_path / "recording.BBCI.mat"
    with h5py.File(path, "w") as h5file:
        refs = h5file.create_group("#refs#")

        def strings(values):
            names = []
            for i, value in enumerate(values):
                names.append(
                    refs.create_dataset(
                        f"name{len(refs)}",
                        data=np.array([[ord(char)] for char in value], dtype=np.uint16),
                    ).ref
                )
            return np.array([names], dtype=h5py.ref_dtype)

        nfo = h5file.create_group("nfo")
        nfo["T"] = [[1000]]
        nfo["fs"] = [[100]]
        nfo["clab"] = strings([f"C{i}" for i in range(16)])
        nfo["className"] = strings(class_names)
        for i in range(16):
            h5file[f"ch{i + 1}"] = np.zeros((1, 1000))
        mrk = h5file.create_group("mrk")
        mrk["time"] = [[1000, 3000, 5000]]
        mrk.create_group("event")["desc"] = [[1, 2, 3]]
        mrk["y"] = np.eye(3, 4)

    raw = BBCIDataset(str(path), check_class_names=check_class_names).load()

    assert len(raw.ch_names) == 17
    assert raw.annotations.description.tolist() == class_names[:3]
    np.testing.assert_array_equal(raw.get_data(picks="stim")[0, [100, 300, 500]], event_codes)
