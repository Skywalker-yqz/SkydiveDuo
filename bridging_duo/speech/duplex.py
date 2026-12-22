"""duplex synchronized four-stream forward pass and 120 ms greedy decoding."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .layers import SpeechStack


@dataclass(frozen=True)
class Slot:
    """Inputs at one 24 ms position. An absent input uses the learned neutral vector."""

    l1: int | None = None
    l2: int | None = None
    frame: torch.Tensor | None = None
    cam_frame: torch.Tensor | None = None
    speaker: int | None = None
    code: int | None = None
    phase: int | None = None
    control: int | None = None
    cam: torch.Tensor | None = None
    s1_to_l1: bool = True
    s2_to_l2: bool = True


@dataclass(frozen=True)
class Session:
    """Only the cache, feedback token and gate are carried from one tick to the next."""

    cache: tuple | None = None
    active: bool = False
    last_code: int | None = None
    last_control: int | None = 1  # duplex starts with the no-output control on S2.


def speaking(previous, probability, mode):
    """Two thresholds prevent a noisy probability near 0.5 from toggling playback."""
    if mode in ("listen", "think", "tool_call", "await_tool", "barge_in"):
        return False
    if mode != "auto":
        raise ValueError("Invalid speaking mode")
    return probability >= (0.35 if previous else 0.55)


def select_code(audio, controls, phase, muted):
    """Return an interleaved local DuoCodec ID or None for recording end/silence."""
    if phase not in range(5):
        raise ValueError("Expected a phase from 0 to 4")
    if muted:
        return None
    offset, end = (0, 1024) if phase < 2 else (1024, 5120)
    score, index = audio[offset:end].max(-1)
    if phase == 0 and controls[1] > score:
        return None
    return int(index) + offset


class Duo(SpeechStack):
    """Shared weights, separate causal histories, one input frame and five slots per tick."""

    def __init__(self, directory, parent, device="cpu", language_bits=2, speech_bits=8):
        super().__init__(
            directory, parent, device, speech_bits, language_bits, duplex=True
        )

    def embed(self, slots):
        """Represent each language/speech pair as a separate batch row."""
        length = len(slots)
        if not length:
            raise ValueError("At least one slot is required")
        w = self.w
        nl = w["neutral_emb_L"].bfloat16().expand(2, length, -1).clone()
        ns = w["neutral_emb_S"].bfloat16().expand(2, length, -1).clone()
        tokens = None
        for t, item in enumerate(slots):
            for i, token in enumerate((item.l1, item.l2)):
                if token is not None:
                    if tokens is None:
                        tokens = self.base.head("embed_tokens.weight")
                    if not 0 <= token < tokens.shape[0]:
                        raise ValueError("Invalid language token")
                    nl[i, t] = tokens[token]
            if item.speaker is not None:
                if item.speaker not in range(10):
                    raise ValueError("Speaker slot must be 0..9")
                spk = w["l1_speaker_slot_emb.weight"][item.speaker]
                nl[0, t] += w["l1_speaker_emb_gate"].tanh().bfloat16() * spk
            if item.frame is not None:
                frame = item.frame.to(self.device).reshape(1, 2048)
                ns[0, t] = self.project("aut_proj_S1", self.feature("aut", frame))[0]
            if item.cam_frame is not None:
                if item.frame is None:
                    raise ValueError("CAM frame requires an aligned AuT input")
                feats = item.cam_frame.to(self.device).reshape(1, 512)
                delta = self.project(
                    "cam_frame_proj_S1", self.feature("cam_frame", feats)
                )[0]
                ns[0, t] += w["cam_frame_gate"].tanh().bfloat16() * delta
            if sum(v is not None for v in (item.code, item.cam, item.control)) > 1:
                raise ValueError("Only one S2 input is permitted per slot")
            if item.code is not None:
                if item.phase not in range(5) or not 0 <= item.code < 5120:
                    raise ValueError("Expected a phased DuoCodec code")
                if (item.phase < 2) != (item.code < 1024):
                    raise ValueError("Code outside the selected phase's codebook")
                ns[1, t] = (
                    w["embed_audio_S2.weight"][item.code]
                    + w["codec_phase_S2.weight"][item.phase]
                )
            elif item.control is not None:
                if item.control not in range(16):
                    raise ValueError("Expected an S2 control from 0 to 15")
                ns[1, t] = w["embed_ctrl_S.weight"][item.control]
            elif item.cam is not None:
                ns[1, t] = self.project(
                    "cam_proj_S2", item.cam.to(self.device).reshape(1, 192)
                )[0]
        mask = torch.tensor(
            [[s.s1_to_l1 for s in slots], [s.s2_to_l2 for s in slots]],
            device=self.device,
            dtype=torch.bfloat16,
        ).unsqueeze(-1)
        return nl, ns, mask

    def heads(self, language, speech):
        l1, l2 = language.unbind()
        s1, s2 = speech.unbind()
        voice = torch.cat((l2, s2), -1)
        hear = torch.cat((l1, s1), -1)
        reply = torch.cat((l2, s1, s2), -1)
        spk = self.feature("s1_spk", s1)
        ptr = self.feature("l1_ptr", hear)
        return {
            "l1": l1,
            "l2": l2,
            "s1": s1,
            "s2": s2,
            "audio": self.project("audio_head", voice).float(),
            "controls": self.project("audio_control_head", voice).float(),
            "outspoken": self.project("outspoken_head", voice).squeeze(-1).float(),
            "cam": self.project("cam_out_head", voice).float(),
            "l1_control": self.project(
                "l1_ctrl_head", self.feature("l1_ctrl", hear)
            ).float(),
            "l2_control": self.project(
                "l2_ctrl_head", self.feature("l2_ctrl", reply)
            ).float(),
            "speaker_key": F.normalize(
                self.project("s1_spk_proj_2", spk).float(), dim=-1, eps=1e-6
            ),
            "speaker_query": F.normalize(
                self.project("l1_ptr_query", ptr).float(), dim=-1, eps=1e-6
            ),
            "activity": self.project("sd_activity_head", ptr).float(),
        }

    def forward(self, slots, state=None, *, directions=(True, True)):
        """Execute an arbitrary aligned input sequence and return outputs and the new cache."""
        language, speech, mask = self.embed(slots)
        nl, ns, cache = self.run(
            language, speech, state, mask=mask, directions=directions
        )
        return self.heads(nl, ns), cache

    @torch.no_grad()
    def tick(
        self,
        frame,
        session=None,
        *,
        l1=(),
        l2=(),
        mode="auto",
        cam_frame=None,
        directions=(True, True)
    ):
        """Advance five slots, retaining both histories even while the output is muted."""
        if len(l1) > 5 or len(l2) > 5:
            raise ValueError("A tick has five slots per language stream")
        session = Session() if session is None else session
        state, active = session.cache, session.active
        code = session.last_code
        ctrl = session.last_control if code is None else None
        group = []
        for phase in range(5):
            slot = Slot(
                l1=l1[phase] if phase < len(l1) else None,
                l2=l2[phase] if phase < len(l2) else None,
                frame=frame if phase == 0 else None,
                cam_frame=cam_frame if phase == 0 else None,
                code=code,
                phase=(phase - 1) % 5 if code is not None else None,
                control=ctrl,
                s1_to_l1=frame is not None,
            )
            out, state = self.forward([slot], state, directions=directions)
            if phase == 0:
                probability = float(out["outspoken"][0].sigmoid())
                active = speaking(active, probability, mode)
                muted = not active
            code = select_code(out["audio"][0], out["controls"][0], phase, muted)
            muted = code is None
            ctrl = 1 if muted else None
            if not muted:
                group.append(code)
        return {"codes": group, "probability": probability, "last": out}, Session(
            state, active, code, ctrl
        )

    @torch.no_grad()
    def generate_text(
        self,
        prefix,
        state=None,
        *,
        stream="l2",
        max_tokens=64,
        stop_ids=(248044, 248046),
        directions=(True, True)
    ):
        """Probe one language stream after a prefill, keeping other inputs neutral."""
        if stream not in ("l1", "l2") or len(prefix) == 0:
            raise ValueError("Provide an L1 or L2 prefix")

        def slot(token):
            return Slot(**{stream: int(token)}, s1_to_l1=False, s2_to_l2=True)

        output, state = self.forward(
            [slot(t) for t in prefix], state, directions=directions
        )
        ids = []
        for _ in range(max_tokens):
            token = int(self.text_logits(output[stream][-1]).argmax())
            output, state = self.forward([slot(token)], state, directions=directions)
            if token in stop_ids:
                break
            ids.append(token)
        return ids, state
