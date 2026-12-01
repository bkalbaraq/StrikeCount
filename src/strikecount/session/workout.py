"""Guided workouts: a list of steps ("20 jabs", "10 one-twos"...) done at your own pace.

A workout is a training session *and* a labelled recording. Each step says
how many punches to throw. When you finish a step you confirm how many you
really threw (it's fine to do more or fewer). That true number goes into the
recording next to what the app counted, so ``scripts/replay.py`` can score
the detector on every workout automatically.

There is no time limit: between steps the session waits, paused, until you
press Space.

Workouts are YAML files in ``config/workouts/``::

    name: Full punch test
    steps:
      - name: Jabs
        say: Throw 20 jabs, one at a time
        reps: 20
        left: 1      # punches per rep with the left hand
        right: 0     # ...and with the right hand
      - name: One-twos
        say: Throw 10 one-twos (jab, cross)
        reps: 10
        left: 1
        right: 1

Sparring drills add ``mode: sparring`` and, per step, ``fighter: A`` or ``B``:
that fighter throws the punches while the other one only defends, so the
true count is known for BOTH fighters (the defender's is 0). A step without a
fighter and with ``reps: 0`` means nobody punches.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from ..config import CONFIG_DIR
from .camera_position import CameraPosition

WORKOUTS_DIR = CONFIG_DIR / "workouts"


@dataclass
class Step:
    name: str
    say: str
    reps: int = 0
    left: int = 0  # punches per rep, left hand
    right: int = 0  # punches per rep, right hand
    fighter: str = ""  # sparring drills: "A" or "B" throws, the other only defends

    def expected(self, reps_done: int) -> tuple[int, int]:
        return reps_done * self.left, reps_done * self.right


@dataclass
class Workout:
    name: str
    steps: list[Step]
    path: Path | None = None
    mode: str = ""  # "sparring" for two-person drills (the app switches to sparring mode)


@dataclass
class StepResult:
    step: str
    reps_planned: int
    reps_done: int | None  # None = "lost count" (unsure)
    expected_left: int | None
    expected_right: int | None
    counted_left: int  # sparring drill: the fighter who threw
    counted_right: int
    seconds: float
    fighter: str = ""  # sparring drill: who threw ("A"/"B")
    other_left: int = 0  # sparring drill: what was counted for the defender (should be 0)
    other_right: int = 0

    @property
    def unsure(self) -> bool:
        return self.reps_done is None

    @property
    def error(self) -> int:
        """Punches counted too many plus missed (sure steps only), defender's counts included."""
        if self.unsure:
            return 0
        missed_or_extra = (abs(self.counted_left - (self.expected_left or 0))
                           + abs(self.counted_right - (self.expected_right or 0)))
        return missed_or_extra + self.other_left + self.other_right


def load_workout(path: Path) -> Workout:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    steps = []
    for i, s in enumerate(data.get("steps") or []):
        if "name" not in s:
            raise ValueError(f"{path.name}: step {i + 1} needs a name")
        fighter = str(s.get("fighter", "") or "").upper()
        if fighter not in ("", "A", "B"):
            raise ValueError(f"{path.name}: step {i + 1}: fighter must be A or B")
        steps.append(Step(str(s["name"]), str(s.get("say", s["name"])), int(s.get("reps", 0)),
                          int(s.get("left", 0)), int(s.get("right", 0)), fighter))
    if not steps:
        raise ValueError(f"{path.name}: no steps")
    return Workout(str(data.get("name", path.stem)), steps, path, str(data.get("mode", "") or ""))


def load_workouts(folder: Path = WORKOUTS_DIR) -> list[Workout]:
    """Every workout in the folder (files that fail to load are skipped)."""
    out = []
    for path in sorted(folder.glob("*.yaml")):
        try:
            out.append(load_workout(path))
        except (OSError, ValueError, TypeError, yaml.YAMLError):
            continue
    return out


class WorkoutRun:
    """Where you are in a workout, and the results so far."""

    def __init__(self, workout: Workout, camera_position: CameraPosition | None = None):
        self.workout = workout
        self.camera_position = camera_position
        self.index = 0
        self.results: list[StepResult] = []
        self.started = time.time()

    @property
    def done(self) -> bool:
        return self.index >= len(self.workout.steps)

    @property
    def step(self) -> Step:
        return self.workout.steps[self.index]

    @property
    def progress(self) -> str:
        return f"Step {self.index + 1} of {len(self.workout.steps)}"

    def finish_step(self, reps_done: int | None, counted_left: int, counted_right: int,
                    seconds: float, other_left: int = 0, other_right: int = 0) -> StepResult:
        """Close the current step. ``reps_done`` None means "I lost count".

        In a sparring drill, ``counted_*`` are the punching fighter's counts and
        ``other_*`` the defender's.
        """
        step = self.step
        exp = step.expected(reps_done) if reps_done is not None else (None, None)
        result = StepResult(step.name, step.reps, reps_done, exp[0], exp[1], counted_left, counted_right, seconds,
                            step.fighter, other_left, other_right)
        self.results.append(result)
        self.index += 1
        return result

    def marker(self, result: StepResult) -> str:
        """The text written into the recording when a step ends (read back by replay)."""
        n = len(self.results)
        head = (f"reset (count was {result.counted_left + result.counted_right}: "
                f"L{result.counted_left} R{result.counted_right}) step {n}: {result.step}")
        tail = f" by {result.fighter}" if result.fighter else ""
        if result.unsure:
            return head + " unsure" + tail
        return head + f" expect L{result.expected_left} R{result.expected_right}" + tail

    def summary(self) -> dict:
        sure = [r for r in self.results if not r.unsure]
        thrown = sum((r.expected_left or 0) + (r.expected_right or 0) for r in sure)
        counted = sum(r.counted_left + r.counted_right + r.other_left + r.other_right for r in sure)
        off = sum(r.error for r in sure)
        out = {
            "workout": self.workout.name,
            "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started)),
            "steps": [asdict(r) for r in self.results],
            "punches_thrown": thrown,
            "punches_counted": counted,
            "miscounted": off,  # over- plus under-counts, steps with a known true count only
        }
        if self.camera_position is not None:
            out["camera_position"] = self.camera_position.to_dict()
        return out

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.summary(), indent=2), encoding="utf-8")
        return path


@dataclass
class Prompt:
    """The confirm question after N: how many reps did you really do?"""

    step: Step
    typed: str = field(default="")

    def text(self) -> str:
        if not self.step.reps:
            return "No punches planned in this step. Enter = done. (Esc = go back)"
        planned = f"{self.step.reps} × {self.step.name.lower()}" if self.step.reps else self.step.name
        if self.step.fighter:
            planned += f" by {self.step.fighter}"
        if self.typed:
            who = f"{self.step.fighter} threw" if self.step.fighter else "You threw"
            return f"{who} {self.typed}? Press Enter to confirm (Backspace to fix, Esc to go back)"
        return (f"Planned: {planned}. Enter = exactly that. Threw a different number? "
                f"Type it, then Enter. (U = lost count, Esc = go back)")

    def reps(self) -> int:
        return int(self.typed) if self.typed else self.step.reps
