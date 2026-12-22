"""Selective low-rank bridge tuning with frozen language and speech towers."""

from copy import copy

from torch import nn


class LinkTuner(nn.Module):
    """Train specified CrossLink factors while sharing the rest of the loaded model.

    Pass selections such as {63: ("o_s2l", "ffn_gu_l2s")}. The state dict only
    contains the selected FP32 factors. Use the model's original device.
    """

    def __init__(self, model, selections):
        super().__init__()
        self.base = model
        self.factors = nn.ParameterDict()
        self.bindings = {}
        for i, ports in selections.items():
            if type(i) is not int or not 0 <= i < len(model.layers):
                raise ValueError("Invalid layer index")
            weights = model.layers[i].weights
            for port in ports:
                if (
                    not (port.startswith("c_sym_") or port.endswith(("_l2s", "_s2l")))
                    or port + ".A.weight" not in weights
                ):
                    raise ValueError(f"No low-rank bridge {port} in layer {i}")
                for key, value in weights.items():
                    if key.startswith(port + "."):
                        name = f"layer_{i:02d}__" + key.replace(".", "__")
                        self.factors[name] = nn.Parameter(
                            value.detach().float().clone()
                        )
                        self.bindings.setdefault(i, {})[key] = name
        if not self.bindings:
            raise ValueError("Select at least one CrossLink")

    def adapted(self):
        """Create a view that uses current factors without changing the base model."""
        model = copy(self.base)
        model.layers = list(model.layers)
        for i, keys in self.bindings.items():
            layer = copy(model.layers[i])
            layer.weights = dict(layer.weights)
            for key, name in keys.items():
                layer.weights[key] = self.factors[name]
            model.layers[i] = layer
        return model

    def forward(self, *args, **kwargs):
        return self.adapted().forward(*args, **kwargs)
