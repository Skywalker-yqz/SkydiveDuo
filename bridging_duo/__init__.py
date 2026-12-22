"""Portable components of Bridging DUO."""

MODEL_NAMES = {
    "duplex": "Bridging DUO",
    "audio-mot": "Bridging DUO-AudioMoT",
    "duo-editx": "Bridging DUO-EditX",
}


def model_name(value):
    """Normalize a short architecture identifier to its checkpoint name."""
    return MODEL_NAMES.get(value, value)
