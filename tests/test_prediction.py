import numpy as np
import pandas as pd
import pytest

from mlops.prediction import positive_probabilities, predict_with_threshold
from mlops.validation import validate_split_pair


class ReversedClassModel:
    classes_ = [1, 0]

    def predict_proba(self, features):
        return np.tile([[0.8, 0.2]], (len(features), 1))


def test_positive_class_and_threshold_are_shared():
    features = pd.DataFrame({"x": [1, 2]})
    probabilities, predictions = predict_with_threshold(ReversedClassModel(), features, 0.5)
    assert probabilities.tolist() == [0.8, 0.8]
    assert predictions.tolist() == [1, 1]
    assert positive_probabilities(ReversedClassModel(), features).tolist() == [0.8, 0.8]


def test_split_overlap_is_rejected():
    train = pd.DataFrame({"customer_id": ["a", "b"]})
    test = pd.DataFrame({"customer_id": ["b", "c"]})
    with pytest.raises(ValueError, match="overlap"):
        validate_split_pair(train, test)
