"""The skills in this lab and the settings that make them different.

Walking and standing share one simulation, one trainer, and one network shape.
A skill that needs another body or an object gets its own package next to
`skills/locomotion`.
"""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Skill:
    name: str
    task: str
    speed: float  # commanded forward speed in m/s
    stepping: bool  # follow the stepping rhythm, or keep both feet down
    train_push: float  # largest random push in training, in m/s
    practice_push: float
    test_push: float
    million_steps: float
    first_test_seed: int  # 32 starts, never used for training or for choosing a setting

    @property
    def folder(self):
        return ROOT / "artifacts" / self.name

    @property
    def held_out_seeds(self):
        return list(range(self.first_test_seed, self.first_test_seed + 32))


SKILLS = {
    skill.name: skill
    for skill in (
        Skill(
            name="stand",
            task="stand still for 20 s and recover from pushes",
            speed=0.0,
            stepping=False,
            train_push=0.8,
            practice_push=0.6,
            test_push=0.6,
            million_steps=4.0,
            first_test_seed=9_200_000,
        ),
        Skill(
            name="walk",
            task="walk forward at 0.5 m/s for 20 s",
            speed=0.5,
            stepping=True,
            train_push=0.4,
            practice_push=0.3,
            test_push=0.4,
            million_steps=12.0,
            first_test_seed=9_100_000,
        ),
    )
}
