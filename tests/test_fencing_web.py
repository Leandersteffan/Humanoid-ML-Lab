"""The website fences with its own copy of the physics, the networks, and the referee. It has to match."""

import json
import shutil
import subprocess

import numpy as np
import pytest
import torch

from skills.catalog import ROOT
from skills.fencing.tactics import HALF, MIDDLE, Bouts, coach, new_plan
from skills.fencing.train_tactics import FOLDER, load
from skills.locomotion.ppo import load_policy, policy_fn

DECISIONS = 120
WEB = ROOT / "web" / "data" / "fencing"


class Steady:
    """Random numbers without any randomness, because both sides cannot draw the same ones."""

    def normal(self, mean, spread, size=None):
        return np.zeros(size)

    def uniform(self, low, high, size=None):
        return np.zeros(size)

    def integers(self, low, high, size=None):
        return np.zeros(size, dtype=int)


def python_bout(distance):
    """The trained fencer against the scripted attacker, who gives it something to parry."""
    env = Bouts(1, policy_fn(load_policy(FOLDER / "moves" / "final.pt")))
    fencer = load(FOLDER / "tactics" / "final.pt")
    env.rng = Steady()
    env.begin(np.array([0]), np.array([distance]), np.array([0.3]))
    plan, partner = new_plan(2), np.random.default_rng(5)
    log = {"orders": [], "views": [], "plans": [], "poses": [], "states": [], "over": None}
    advance = env.world.advance

    def watched(targets):
        log["states"].append(env.world.state[0, 1:].tolist())
        advance(targets)
        log["poses"].append(env.world.state[0, 1:85].copy())

    env.world.advance = watched
    for k in range(DECISIONS):
        seen = env.view()
        with torch.no_grad():
            scores, mean = fencer.plan(torch.as_tensor(seen))
        env.rng = partner
        move, ask = coach(env, np.array([-1, 2]), plan)
        env.rng = Steady()
        move[0], ask[0] = int(scores[0].argmax()), MIDDLE + HALF * np.clip(mean[0].numpy(), -1, 1)
        log["views"].append(seen)
        log["plans"].append(np.concatenate([scores.numpy(), mean.numpy()], axis=1))
        log["orders"].append([{"move": int(m), "ask": a.tolist()} for m, a in zip(move, ask)])
        _, over, _ = env.decide(move, ask)
        if over.any():  # the website stops here as well
            log["over"] = k
            break
    return env, log


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
@pytest.mark.parametrize("distance", [1.8, 2.2, 2.6, 2.9])
def test_javascript_fences_like_python(distance):
    env, log = python_bout(distance)
    assert len(log["orders"]) > 20
    order = {"orders": log["orders"], "states": log["states"], "distance": distance, "middle": 0.3}
    result = subprocess.run(["node", "tests/bout_check.mjs", str(WEB)], cwd=ROOT, input=json.dumps(order),
                            capture_output=True, text=True, check=True)
    web = json.loads(result.stdout)
    # Blades that graze make tiny differences grow, so every step starts from the same state.
    assert np.allclose(web["views"], log["views"], atol=2e-3)
    assert np.allclose(web["plans"], log["plans"], atol=2e-2)
    apart = np.abs(np.array(web["poses"]) - log["poses"]).max(axis=1)
    assert np.quantile(apart, 0.95) < 1e-4 and apart.max() < 0.02
    ours = [None if np.isinf(t) else t for t in env.first]
    for mine, theirs in zip(ours, web["first"]):
        assert (mine is None) == (theirs is None) and abs((mine or 0) - (theirs or 0)) <= 2
    assert np.allclose(web["force"], env.force, rtol=0.05, atol=5)
    assert [p["side"] for p in web["parries"]] == np.repeat([0, 1], env.parries).tolist()
    assert (web["result"] is None) == (log["over"] is None)
