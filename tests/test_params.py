import numpy as np
import torch

from ensemble_ppml.models import build_model
from ensemble_ppml.utils.params import (
    param_template,
    state_dict_to_vector,
    vector_to_state_dict,
)


def test_vector_roundtrip_preserves_values():
    model = build_model({"name": "cnn", "num_classes": 10})
    sd = model.state_dict()
    template = param_template(sd)

    vec = state_dict_to_vector(sd)
    rebuilt = vector_to_state_dict(vec, template)

    assert set(rebuilt.keys()) == set(sd.keys())
    for name in sd:
        assert rebuilt[name].shape == sd[name].shape
        assert torch.allclose(rebuilt[name], sd[name].float(), atol=1e-6)


def test_vector_length_matches_param_count():
    model = build_model({"name": "cnn", "num_classes": 10})
    vec = state_dict_to_vector(model.state_dict())
    n_params = sum(p.numel() for p in model.state_dict().values())
    assert vec.shape == (n_params,)
    assert vec.dtype == np.float64
