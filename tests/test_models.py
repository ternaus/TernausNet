import warnings

import pytest
from torch import nn

from ternausnet.models import UNet11, UNet16


@pytest.mark.parametrize("model_class", [UNet11, UNet16])
def test_builds_without_warnings(model_class: type[nn.Module]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model_class()
