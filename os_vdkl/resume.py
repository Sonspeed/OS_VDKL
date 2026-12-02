"""Epoch-level resume for finetune.py.

After every finished epoch all ranks write a DeepSpeed checkpoint (model,
optimizer and LR scheduler) under ``<resume_dir>/epoch<N>`` plus a per-rank
file with the RNG states and the SGO replay buffer. Rank 0 then writes
``state.json``; a resume only trusts tags named there, so a crash in the middle
of a save falls back to the previous epoch. Older tags are deleted, keeping one.
"""

import json
import os
import random
import shutil

import numpy as np
import torch
import torch.distributed as dist

STATE_FILE = "state.json"


def resume_dir(args):
    return args.resume_dir or os.path.join(args.save, "resume")


def _rank():
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def _set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"])


def save_epoch_state(args, model, epochs_done, counters, replay_buffer=None):
    """Called by every rank right after epoch ``epochs_done`` (1-based) finishes."""
    root = resume_dir(args)
    tag = f"epoch{epochs_done}"
    client = dict(counters)
    client["epochs_done"] = int(epochs_done)
    model.save_checkpoint(root, tag=tag, client_state=client)

    replay = []
    if replay_buffer is not None:
        replay = [tuple(entry) for entry in replay_buffer.replay_memory]
    torch.save({"rng": _rng_state(), "replay": replay}, os.path.join(root, tag, f"extra_rank{_rank()}.pt"))
    _barrier()

    if _rank() == 0:
        tmp = os.path.join(root, STATE_FILE + ".tmp")
        with open(tmp, "w") as handle:
            json.dump({"tag": tag, "epochs_done": int(epochs_done), "global_step": counters.get("global_step")}, handle)
        os.replace(tmp, os.path.join(root, STATE_FILE))
        for name in os.listdir(root):
            path = os.path.join(root, name)
            if name.startswith("epoch") and name != tag and os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
    _barrier()


def load_epoch_state(args, model, replay_buffer=None):
    """Restore the last committed epoch. Returns the counters dict, or None if there is none."""
    root = resume_dir(args)
    state_path = os.path.join(root, STATE_FILE)
    if not os.path.exists(state_path):
        return None
    with open(state_path) as handle:
        tag = json.load(handle)["tag"]
    load_path, client = model.load_checkpoint(
        root, tag=tag, load_optimizer_states=True, load_lr_scheduler_states=True,
    )
    if load_path is None:
        raise RuntimeError(f"resume state {root}/{tag} is listed in {STATE_FILE} but could not be loaded")

    extra_path = os.path.join(root, tag, f"extra_rank{_rank()}.pt")
    if os.path.exists(extra_path):
        try:
            extra = torch.load(extra_path, map_location="cpu", weights_only=False)
        except TypeError:
            extra = torch.load(extra_path, map_location="cpu")
        _set_rng_state(extra["rng"])
        if replay_buffer is not None:
            for entry in extra.get("replay", []):
                replay_buffer.replay_memory.append(replay_buffer.data(*entry))
    return client
