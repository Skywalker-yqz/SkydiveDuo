"""Greedy or teacher-forced planning with synchronized L1 and L2 histories."""

import torch
import torch.nn.functional as F

BLANK = 248076
END = 248046
DEFAULT_DIALOGUE = "你是一个自然、亲切、简洁的实时全双工语音助手。请用与用户相同的语言，口语化地简短回答。"


@torch.inference_mode()
def wave_features(path, recognizer, device="cpu"):
    """Encode a local turn and release the frontend before loading the recognizer."""
    from ..frontend import AuT15B, read_wav16k
    from .recognition import Recognizer

    samples = read_wav16k(path)
    if len(samples) < 160:
        raise ValueError("Use a waveform of at least 10 ms")
    frontend = AuT15B.from_pretrained(recognizer, mode="duo-editx", device=device)
    acoustic = frontend(samples)
    del frontend
    return Recognizer(recognizer, device)(acoustic)


def prefixes(encode, system, history):
    base = encode(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n")
    a, b = list(base), list(base)
    for user, assistant in history:
        question = encode(user) + [END]
        reply = encode("\n<|im_start|>assistant\n") + encode(assistant) + [END]
        next_turn = encode("\n<|im_start|>user\n")
        a += question + [-1] * len(reply) + next_turn
        b += question + reply + next_turn
    return a, b


@torch.inference_mode()
def plan(
    listener,
    tok,
    recognition,
    *,
    system=DEFAULT_DIALOGUE,
    history=(),
    target=None,
    max_tokens=64,
    cam=None,
    mute_l1=False,
    cut_bridge=False,
):
    """A compact, offline schedule with a common system prefix on L1 and L2."""

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    l1, l2 = prefixes(encode, system, history)
    flags = {"enable_12": not cut_bridge}
    out = listener(l1, l2, **flags)
    current = -1
    for i in range(len(recognition[0][0])):
        out = listener([current], [-1], recognition, [i], cam, out["state"], **flags)
        current = int(out["logits"][0, -1].argmax())
        if mute_l1 or current in (BLANK, END):
            current = -1
    gate = float(out["gate"][-1].softmax(-1)[1])
    header = encode("<|im_end|>\n<|im_start|>assistant\n")
    gold = None if target is None else encode(target) + [END]
    if gold is not None and len(gold) > max_tokens:
        raise ValueError("Target exceeds the text budget including the end marker")
    nats = 0.0
    answer = []
    finished = mute_l1
    for step in range(len(header) + max_tokens):
        token = int(out["logits"][0, -1].argmax())
        next_l1 = -1 if finished or step >= 32 or token == BLANK else token
        finished = finished or token in (BLANK, END)
        if step < len(header):
            next_l2 = header[step]
        else:
            logits = out["logits"][1, -1]
            if gold is not None:
                next_l2 = gold[len(answer)]
                nats -= float(F.log_softmax(logits, dim=-1)[next_l2])
            else:
                next_l2 = int(logits.argmax())
            answer.append(next_l2)
            if next_l2 == END or len(answer) == max_tokens:
                break
        out = listener([next_l1], [next_l2], state=out["state"], **flags)
    return {
        "text": (
            target
            if target is not None
            else tok.decode(answer, skip_special_tokens=True)
        ),
        "text_nats": nats if gold is not None else None,
        "text_tokens": len(answer),
        "gate_probability": gate,
    }
