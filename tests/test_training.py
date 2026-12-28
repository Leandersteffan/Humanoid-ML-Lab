import numpy as np
import torch

from skills.locomotion.env import WalkBatch
from skills.locomotion.ppo import ActorCritic, compute_gae, policy_fn
from skills.locomotion.train import Trainer


def test_the_policy_reacts_to_its_sensors_after_updates():
    """The first trainer ended up giving the same action in every state."""
    trainer = Trainer(robots=16, horizon=32, threads=2, push_speed=0.0, seed=1)
    for _ in range(8):
        stats = trainer.update()
    obs = WalkBatch(16).reset(range(16))
    actions = policy_fn(trainer.model)(obs)
    assert actions.std(axis=0).mean() > 0.005
    assert stats["explained_variance"] > 0.3


def test_training_can_stop_and_continue(tmp_path):
    first = Trainer(robots=4, horizon=8, threads=1, push_speed=0.0, seed=1)
    first.update()
    first.save_state(tmp_path / "state.pt", {"elapsed": 12.0})
    second = Trainer(robots=4, horizon=8, threads=1, push_speed=0.0, seed=2)
    progress = second.load_state(tmp_path / "state.pt")
    assert progress == {"elapsed": 12.0}
    assert second.steps == first.steps
    for name, value in first.model.state_dict().items():
        assert torch.equal(value, second.model.state_dict()[name])


def test_advantages_stop_at_the_end_of_an_episode():
    rewards = np.array([[1.0], [1.0], [1.0]])
    ends = np.array([[0.0], [1.0], [0.0]])
    _, returns = compute_gae(rewards, np.zeros((3, 1)), ends, np.array([10.0]), 0.5, 1.0)
    assert np.allclose(returns[:, 0], [1.5, 1.0, 6.0])


def test_normalizer_matches_the_data():
    torch.manual_seed(0)
    model = ActorCritic(4, 2)
    data = torch.randn(3000, 4) * 5 + 3
    for part in data.split(1000):
        model.update_normalizer(part)
    assert torch.allclose(model.obs_mean, data.mean(0), atol=0.02)
    assert torch.allclose(model.obs_var, data.var(0), rtol=0.02)
