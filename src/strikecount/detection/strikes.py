"""Rule-based strike detection: each arm is watched one MOVEMENT at a time.

How one arm is watched
----------------------
Every frame, the wrist position is measured relative to its own shoulder and
divided by the torso length (so it doesn't depend on how far you stand from
the camera, or on stepping around).

A **movement** starts when the wrist speeds up. It ends when the wrist turns
around, stops, or changes direction sharply (more than ``max_turn_deg``).
That last rule matters: a rear uppercut is a *dip* followed by a *rise*, and
a rear hook is a *load* followed by a *swing*. Each part becomes its own
movement, judged on its own.

When a movement ends it is judged. It counts as a punch only if it passes
every check (the first one it fails becomes the "rejected" reason shown in
the debug view):

- it covered at least ``min_travel`` and the wrist reached ``min_peak_speed``,
  within ``max_extend_time`` (slower is a reach, not a punch);
- it doesn't head **down** more than ``max_downward`` (dropping your guard,
  dipping before an uppercut, loading a hook);
- it doesn't head **backward**, away from where you face, more than
  ``max_backward`` (winding up). "Forward" is learned from your own straight
  punches;
- it doesn't head back **toward your guard** more than ``max_return``
  (pulling a punch back), unless it rises steeply, which is how an uppercut
  finishes;
- it ends at least ``min_reach`` from your guard (again except rising,
  uppercut-like movements, which only need ``uppercut_min_reach``: a hand
  snapping back up to the chin is not an uppercut);
- a rising movement with a bent elbow covers at least ``bent_min_travel``
  (short rising pushes are feints, especially seen from a low camera);
- either the elbow ends open (``min_open_elbow_deg``, straight punches) or
  the wrist was fast (``bent_arm_min_speed``, hooks and uppercuts);
- it isn't within ``cooldown`` of the last counted punch of that hand, and
  the other hand didn't "punch" at the very same moment (raising both arms).

These rules and their numbers came from replaying my own recorded sessions
(``scripts/replay.py``), not from guesses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..config import BagConfig, StrikeConfig
from .features import ArmPoint, TorsoScale, arm_points
from .filters import OneEuroFilter

GUARD, EXTENDING = "guard", "moving"
SIDES = ("left", "right")
MIN_DT = 1.0 / 60.0  # seconds; see ArmTracker.update


@dataclass
class StrikeEvent:
    """A finished punch attempt: counted, or rejected with a reason."""

    t: float  # time of the peak (same clock as the frame timestamps)
    side: str  # "left" or "right": the boxer's own hand
    counted: bool
    reason: str  # "counted", or why it was rejected
    reach: float  # distance from the guard at the peak, in torso lengths
    travel: float  # distance covered during this punch, in torso lengths
    peak_speed: float  # fastest wrist speed, torso lengths per second
    elbow_deg: float  # straightest elbow angle during the punch (NaN if unknown)
    kind: str  # "straight" or "bent arm" (a first guess; types come later)
    event_id: int = 0
    # Where the fist was at the peak, relative to its shoulder, in torso lengths
    # (x to the right of the image, y DOWN). y = 0.9 means "almost a torso below
    # the shoulder", i.e. hands dropped to the hips.
    peak_x: float = math.nan
    peak_y: float = math.nan
    # Direction the fist moved, from where this punch started to its peak:
    # +1 = straight down, 0 = sideways/forward, -1 = straight up.
    downward: float = math.nan
    fighter: str = ""  # "A" or "B" in sparring (set by the engine), "" otherwise


@dataclass
class ArmSample:
    """One arm's measurements on one frame (what the debug plots draw)."""

    t: float
    extension: float = math.nan
    extension_speed: float = math.nan
    speed: float = math.nan
    elbow_deg: float = math.nan
    state: str = GUARD


@dataclass
class DetectorOutput:
    t: float
    samples: dict[str, ArmSample]
    events: list[StrikeEvent] = field(default_factory=list)


class Facing:
    """Which way the boxer faces in the picture, learned from their own straight punches.

    Jabs and crosses go towards the target, so the average sideways direction
    of recent straight punches says where "forward" is. Until a few have been
    seen, the facing is unknown and the "moving backward" check is off.
    """

    def __init__(self, cfg: StrikeConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.x = 0.0  # smoothed sideways direction of straight punches: +1 = right, -1 = left
        self.seen = 0
        # Set from outside when the direction is simply known: in sparring each
        # fighter faces the opponent (learning it from punches went wrong there,
        # e.g. after counting a few arm movements the wrong way round).
        self.fixed = 0.0

    @property
    def sign(self) -> float:
        """+1 or -1 once known, else 0."""
        if self.fixed:
            return self.fixed
        if self.seen < self.cfg.facing_min_punches or abs(self.x) < 0.3:
            return 0.0
        return 1.0 if self.x > 0 else -1.0

    def learn(self, move: np.ndarray) -> None:
        norm = float(np.linalg.norm(move))
        if norm < 1e-6:
            return
        self.seen += 1
        self.x += 0.2 * (float(move[0]) / norm - self.x)


class ArmTracker:
    """The per-arm movement tracker described at the top of this file."""

    def __init__(self, side: str, cfg: StrikeConfig, facing: Facing | None = None,
                 bag: BagConfig | None = None):
        self.side = side
        self.cfg = cfg
        self.bag = bag
        self.facing = facing or Facing(cfg)
        self.filter = OneEuroFilter(cfg.filter_min_cutoff, cfg.filter_beta)
        self._elbow_filter = OneEuroFilter(cfg.filter_min_cutoff, cfg.filter_beta)
        self._turn_cos = math.cos(math.radians(cfg.max_turn_deg))
        self.reset()

    def reset(self) -> None:
        self.filter.reset()
        self._elbow_filter.reset()
        self.state = GUARD
        self.anchor: np.ndarray | None = None  # resting guard position (torso units, relative to shoulder)
        self._prev: tuple[float, np.ndarray, float] | None = None  # (t, filtered wrist, elbow angle)
        self._prev_reach = 0.0
        self._last_seen: float | None = None
        self._last_wrist_t: float | None = None
        self._last_counted_t = -math.inf
        self._start_t = 0.0
        self._start_pos = np.array([math.nan, math.nan])
        self._peak_d = 0.0  # furthest distance from where this movement started
        self._peak_t = 0.0
        self._peak_pos = np.array([math.nan, math.nan])
        self._peak_elbow = math.nan
        self._max_elbow = math.nan
        self._peak_speed = 0.0
        # Bag mode: impact deceleration + elbow backup state.
        self._prev_fwd_v = 0.0
        self._peak_decel = 0.0
        self._post_peak_min_v = math.inf
        self._forearm: np.ndarray | None = None
        self._used_elbow_backup = False
        self._el_state = GUARD
        self._el_anchor: np.ndarray | None = None
        self._el_prev: tuple[float, np.ndarray] | None = None
        self._el_last_seen: float | None = None
        self._el_start_t = 0.0
        self._el_start_pos = np.array([math.nan, math.nan])
        self._el_peak_d = 0.0
        self._el_peak_t = 0.0
        self._el_peak_pos = np.array([math.nan, math.nan])
        self._el_peak_speed = 0.0

    # -- main entry --------------------------------------------------------
    def update(self, t: float, point: ArmPoint | None) -> tuple[ArmSample, StrikeEvent | None]:
        cfg, bag = self.cfg, self.bag
        max_gap = bag.max_gap if bag is not None else cfg.max_gap
        wrist = None if point is None else point.wrist
        elbow_pos = None if point is None else point.elbow
        elbow_deg = math.nan if point is None else point.elbow_deg

        # Remember the exact forearm offset whenever both wrist and elbow are visible,
        # so switching to elbow bridging when the wrist vanishes is continuous (no step jump).
        if wrist is not None and elbow_pos is not None:
            vec = wrist - elbow_pos
            if float(np.linalg.norm(vec)) <= 0.7:
                self._forearm = vec.copy()

        using_bridge = False
        if wrist is None:
            if (bag is not None and bag.use_elbow_backup and elbow_pos is not None
                    and self.state == EXTENDING and self._forearm is not None
                    and self._last_wrist_t is not None and t - self._last_wrist_t <= max_gap):
                # Wrist vanished mid-punch behind the bag: continue tracking from the visible elbow.
                wrist = elbow_pos + self._forearm
                using_bridge = True
            else:
                event = None
                if self._last_seen is not None and t - self._last_seen > max_gap:
                    if self.state == EXTENDING:
                        event = self._decide()  # judge the movement on what we saw of it
                    self._lose_track()
                if bag is not None and bag.use_elbow_backup and elbow_pos is not None:
                    # Wrist hidden while in guard (at punch start or persistent behind the bag):
                    # track the elbow directly on its own filter (no wrist/elbow jump).
                    el_sample, el_event = self._update_elbow_only(t, elbow_pos)
                    return el_sample, (event or el_event)
                return ArmSample(t, state=self.state), event
        else:
            self._last_wrist_t = t
            self._el_state = GUARD  # real wrist is back: pure-elbow backup stays quiet

        if self._last_seen is not None and t - self._last_seen > max_gap:
            self._lose_track()  # a long gap: velocities across it would be meaningless
        self._last_seen = t

        p = self.filter(wrist, t)
        if self.anchor is None:
            self.anchor = p.copy()
        reach = float(np.linalg.norm(p - self.anchor))

        speed = reach_speed = 0.0
        dt = 0.0
        prev = self._prev
        if prev is not None:
            prev_t, prev_p, _ = prev
            # Frames from a network stream can arrive in bursts (two frames a few
            # ms apart). Dividing by that tiny gap would make a normal movement
            # look impossibly fast, so the time step never counts as less than
            # MIN_DT.
            dt = max(t - prev_t, MIN_DT) if t > prev_t else 0.0
            if dt > 0:
                speed = float(np.linalg.norm(p - prev_p)) / dt
                reach_speed = (reach - self._prev_reach) / dt
        self._prev = (t, p, elbow_deg)
        self._prev_reach = reach

        # Keep the backup elbow anchor in sync while the real arm rests in guard.
        if (bag is not None and bag.use_elbow_backup and elbow_pos is not None and not using_bridge
                and self.state == GUARD and speed < cfg.settle_speed):
            ep = self._elbow_filter(elbow_pos, t)
            if self._el_anchor is None:
                self._el_anchor = ep.copy()
            elif dt > 0:
                k_el = 1.0 - math.exp(-dt / cfg.anchor_time)
                self._el_anchor += k_el * (ep - self._el_anchor)
            self._el_prev = (t, ep)
            self._el_last_seen = t

        event = None
        if self.state == GUARD:
            guard_like = not math.isnan(elbow_deg) and elbow_deg <= cfg.guard_max_elbow_deg
            if not using_bridge and speed < cfg.settle_speed and dt > 0 and guard_like:
                # Still, with the elbow folded like a guard: let the remembered
                # guard position follow slowly. (Hands hanging down have a
                # straight elbow, so dropping your hands doesn't move the guard.)
                k = 1.0 - math.exp(-dt / cfg.anchor_time)
                self.anchor += k * (p - self.anchor)
                reach = float(np.linalg.norm(p - self.anchor))
                self._prev_reach = reach
            if speed >= cfg.start_speed and prev is not None:
                self.state = EXTENDING
                self._start_t, self._start_pos = prev[0], prev[1].copy()
                self._peak_d = float(np.linalg.norm(p - self._start_pos))
                self._peak_t, self._peak_pos = t, p.copy()
                self._peak_elbow = elbow_deg
                self._max_elbow = elbow_deg
                self._peak_speed = speed
                self._prev_fwd_v = speed
                self._peak_decel = 0.0
                self._post_peak_min_v = math.inf
                self._used_elbow_backup = using_bridge
        elif self.state == EXTENDING:
            d = float(np.linalg.norm(p - self._start_pos))
            if d > self._peak_d:
                self._peak_d, self._peak_t, self._peak_pos = d, t, p.copy()
                self._peak_elbow = elbow_deg
            self._peak_speed = max(self._peak_speed, speed)
            if using_bridge:
                self._used_elbow_backup = True
            if not math.isnan(elbow_deg):
                self._max_elbow = (elbow_deg if math.isnan(self._max_elbow)
                                   else max(self._max_elbow, elbow_deg))
            # Bag mode: track forward deceleration for sudden-stop impact evidence.
            if bag is not None and bag.use_impact_stop and prev is not None and dt > 0:
                so_far_v = self._peak_pos - self._start_pos
                n_sf = float(np.linalg.norm(so_far_v))
                v_fwd = float(np.dot(p - prev[1], so_far_v / n_sf)) / dt if n_sf > 1e-6 else speed
                if self._peak_speed >= bag.impact_min_speed:
                    self._peak_decel = max(self._peak_decel, (self._prev_fwd_v - v_fwd) / dt)
                    self._post_peak_min_v = min(self._post_peak_min_v, v_fwd)
                self._prev_fwd_v = v_fwd
            turned = False
            if prev is not None and speed >= cfg.start_speed and self._peak_d >= cfg.min_event_travel:
                # A sharp change of direction ends the movement too: a dip
                # followed by an uppercut, or a hook's load followed by its swing,
                # are two movements, judged separately.
                so_far = self._peak_pos - self._start_pos
                step = p - prev[1]
                denom = float(np.linalg.norm(so_far) * np.linalg.norm(step))
                turned = denom > 0 and float(np.dot(so_far, step)) / denom < self._turn_cos
            if turned:
                event = self._decide()
                # ...and the new movement starts right here, at the turning point.
                self.state = EXTENDING
                self._start_t, self._start_pos = prev[0], prev[1].copy()
                self._peak_d = float(np.linalg.norm(p - self._start_pos))
                self._peak_t, self._peak_pos = t, p.copy()
                self._peak_elbow = self._max_elbow = elbow_deg
                self._peak_speed = speed
                self._prev_fwd_v = speed
                self._peak_decel = 0.0
                self._post_peak_min_v = math.inf
                self._used_elbow_backup = using_bridge
            elif d < self._peak_d - cfg.reversal_drop:
                event = self._decide()  # the wrist turned around: the movement ended
            elif t - self._peak_t >= cfg.peak_hold:
                event = self._decide()  # the wrist stopped
            elif t - self._start_t > cfg.max_extend_time:
                event = self._decide()  # still creeping on: a slow reach

        sample = ArmSample(t, reach, reach_speed, speed, elbow_deg, self.state)
        return sample, event

    # -- helpers -----------------------------------------------------------
    def _decide(self) -> StrikeEvent | None:
        cfg, bag = self.cfg, self.bag
        self.state = GUARD
        travel = self._peak_d
        if travel < cfg.min_event_travel:
            return None  # a twitch: not worth a decision
        assert self.anchor is not None
        reach = float(np.linalg.norm(self._peak_pos - self.anchor))
        start_reach = float(np.linalg.norm(self._start_pos - self.anchor))
        toward_guard = (start_reach - reach) / travel  # +1 = straight back to the guard
        down = self._downward()
        upward = down <= -cfg.uppercut_upward  # an uppercut-like rising movement
        move = self._peak_pos - self._start_pos
        start_y = float(self._start_pos[1])  # how far below the shoulder the movement began
        backward = -self.facing.sign * float(move[0]) / travel  # +1 = straight away from the target
        elbow = self._peak_elbow if not math.isnan(self._peak_elbow) else self._max_elbow
        elbow_open = not math.isnan(elbow) and elbow >= cfg.min_open_elbow_deg
        arm_len = float(np.linalg.norm(self._peak_pos))

        impact = (bag is not None and bag.use_impact_stop
                  and self._peak_speed >= bag.impact_min_speed
                  and self._peak_decel >= bag.impact_min_decel
                  and self._post_peak_min_v <= bag.impact_stop_ratio * self._peak_speed)
        min_travel = bag.impact_min_travel if impact else cfg.min_travel
        min_reach = bag.impact_min_reach if impact else cfg.min_reach
        bent_min_travel = bag.bent_min_travel if impact else cfg.bent_min_travel
        # While bridged via elbow backup, elbow_deg is NaN; still require fast speed so a
        # brief wrist dropout during a slow guard move never bypasses the bent-arm check.
        elbow_ok = elbow_open or (self._used_elbow_backup and math.isnan(elbow)
                                  and self._peak_speed >= cfg.bent_arm_min_speed)

        if travel < min_travel:
            reason = "too short"
        elif self._peak_speed < cfg.min_peak_speed:
            reason = "too slow"
        elif self._peak_t - self._start_t > cfg.max_extend_time:
            reason = "too slow (a reach, not a punch)"
        elif arm_len > cfg.max_arm_length:
            reason = "bad pose (arm too long)"
        elif down > cfg.max_downward:
            reason = "moving down (guard drop or wind-up)"
        elif float(self._peak_pos[1]) > cfg.max_peak_y:
            reason = "ended too low (at the hips)"
        elif backward > cfg.max_backward and not upward:
            reason = "moving backward (wind-up)"
        elif upward and start_y >= cfg.raise_start_y and reach < cfg.raise_max_reach:
            reason = "raising the guard"
        elif upward and reach < cfg.uppercut_min_reach:
            reason = "back up to the guard"
        elif (upward and not math.isnan(elbow) and elbow < cfg.folded_upward_elbow_deg
              and reach < cfg.raise_max_reach):
            reason = "folded arm back to chin"
        elif toward_guard > cfg.max_return and (cfg.return_checks_upward or not upward):
            reason = "pulling back to guard"
        elif reach < min_reach and not upward:
            reason = "too short (stayed near the guard)"
        elif upward and not elbow_ok and travel < bent_min_travel:
            reason = "short bent-arm move (feint?)"
        elif not elbow_ok and not impact and self._peak_speed < cfg.bent_arm_min_speed:
            reason = "bent arm and too slow (guard move?)"
        elif self._peak_t - self._last_counted_t < cfg.cooldown:
            reason = "too soon after the last one"
        else:
            reason = "counted"
        counted = reason == "counted"
        if counted:
            self._last_counted_t = self._peak_t
            if not math.isnan(elbow) and elbow >= cfg.straight_elbow_deg:
                self.facing.learn(move)
        if self._used_elbow_backup:
            kind = "elbow backup"
        elif impact and not (not math.isnan(elbow) and elbow >= cfg.straight_elbow_deg):
            kind = "impact"
        else:
            kind = "straight" if not math.isnan(elbow) and elbow >= cfg.straight_elbow_deg else "bent arm"
        return StrikeEvent(self._peak_t, self.side, counted, reason, reach, travel,
                           self._peak_speed, elbow, kind,
                           peak_x=float(self._peak_pos[0]), peak_y=float(self._peak_pos[1]),
                           downward=down)

    def _update_elbow_only(self, t: float, elbow_pos: np.ndarray) -> tuple[ArmSample, StrikeEvent | None]:
        """Bag-mode fallback when the wrist stays hidden behind the bag for a whole punch."""
        cfg, bag = self.cfg, self.bag
        assert bag is not None
        if self._el_last_seen is not None and t - self._el_last_seen > bag.max_gap:
            self._elbow_filter.reset()
            self._el_prev = None
            self._el_state = GUARD
        self._el_last_seen = t

        ep = self._elbow_filter(elbow_pos, t)
        if self._el_anchor is None:
            self._el_anchor = ep.copy()
        reach = float(np.linalg.norm(ep - self._el_anchor))

        speed = 0.0
        dt = 0.0
        prev = self._el_prev
        if prev is not None:
            prev_t, prev_p = prev
            dt = max(t - prev_t, MIN_DT) if t > prev_t else 0.0
            if dt > 0:
                speed = float(np.linalg.norm(ep - prev_p)) / dt
        self._el_prev = (t, ep)

        event = None
        if self._el_state == GUARD:
            if speed < cfg.settle_speed and dt > 0:
                k = 1.0 - math.exp(-dt / cfg.anchor_time)
                self._el_anchor += k * (ep - self._el_anchor)
                reach = float(np.linalg.norm(ep - self._el_anchor))
            if speed >= bag.elbow_start_speed and prev is not None:
                self._el_state = EXTENDING
                self._el_start_t, self._el_start_pos = prev[0], prev[1].copy()
                self._el_peak_d = float(np.linalg.norm(ep - self._el_start_pos))
                self._el_peak_t, self._el_peak_pos = t, ep.copy()
                self._el_peak_speed = speed
        elif self._el_state == EXTENDING:
            d = float(np.linalg.norm(ep - self._el_start_pos))
            if d > self._el_peak_d:
                self._el_peak_d, self._el_peak_t, self._el_peak_pos = d, t, ep.copy()
            self._el_peak_speed = max(self._el_peak_speed, speed)
            turned = False
            if prev is not None and speed >= bag.elbow_start_speed and self._el_peak_d >= cfg.min_event_travel * 0.6:
                so_far = self._el_peak_pos - self._el_start_pos
                step = ep - prev[1]
                denom = float(np.linalg.norm(so_far) * np.linalg.norm(step))
                turned = denom > 0 and float(np.dot(so_far, step)) / denom < self._turn_cos
            if turned:
                event = self._decide_elbow()
                self._el_state = EXTENDING
                self._el_start_t, self._el_start_pos = prev[0], prev[1].copy()
                self._el_peak_d = float(np.linalg.norm(ep - self._el_start_pos))
                self._el_peak_t, self._el_peak_pos = t, ep.copy()
                self._el_peak_speed = speed
            elif d < self._el_peak_d - cfg.reversal_drop * 0.7:
                event = self._decide_elbow()
            elif t - self._el_peak_t >= cfg.peak_hold:
                event = self._decide_elbow()
            elif t - self._el_start_t > cfg.max_extend_time:
                event = self._decide_elbow()

        return ArmSample(t, reach, 0.0, speed, math.nan, self._el_state), event

    def _decide_elbow(self) -> StrikeEvent | None:
        cfg, bag = self.cfg, self.bag
        assert bag is not None and self._el_anchor is not None
        self._el_state = GUARD
        travel = self._el_peak_d
        if travel < cfg.min_event_travel * 0.6:
            return None
        reach = float(np.linalg.norm(self._el_peak_pos - self._el_anchor))
        start_reach = float(np.linalg.norm(self._el_start_pos - self._el_anchor))
        toward_guard = (start_reach - reach) / travel
        move = self._el_peak_pos - self._el_start_pos
        down = float(move[1]) / travel if travel > 1e-6 else 0.0
        upward = down <= -cfg.uppercut_upward
        backward = -self.facing.sign * float(move[0]) / travel

        if travel < bag.elbow_min_travel:
            reason = "too short"
        elif self._el_peak_speed < bag.elbow_min_speed:
            reason = "too slow"
        elif self._el_peak_t - self._el_start_t > cfg.max_extend_time:
            reason = "too slow (a reach, not a punch)"
        elif down > cfg.max_downward:
            reason = "moving down (guard drop or wind-up)"
        elif float(self._el_peak_pos[1]) > cfg.max_peak_y:
            reason = "ended too low (at the hips)"
        elif backward > cfg.max_backward and not upward:
            reason = "moving backward (wind-up)"
        elif toward_guard > cfg.max_return and (cfg.return_checks_upward or not upward):
            reason = "pulling back to guard"
        elif reach < bag.elbow_min_reach and not upward:
            reason = "too short (stayed near the guard)"
        elif self._el_peak_t - self._last_counted_t < cfg.cooldown:
            reason = "too soon after the last one"
        else:
            reason = "counted"
        counted = reason == "counted"
        if counted:
            self._last_counted_t = self._el_peak_t
        return StrikeEvent(self._el_peak_t, self.side, counted, reason, reach, travel,
                           self._el_peak_speed, math.nan, "elbow backup",
                           peak_x=float(self._el_peak_pos[0]), peak_y=float(self._el_peak_pos[1]),
                           downward=down)

    def _downward(self) -> float:
        move = self._peak_pos - self._start_pos
        norm = float(np.linalg.norm(move))
        return float(move[1]) / norm if norm > 1e-6 else 0.0

    def _lose_track(self) -> None:
        self.filter.reset()
        self._prev = None
        self._last_seen = None
        self.state = GUARD
        self._used_elbow_backup = False


class StrikeDetector:
    """Frame-by-frame strike detection for one boxer (both arms)."""

    def __init__(self, cfg: StrikeConfig, keypoint_threshold: float = 0.3,
                 bag: BagConfig | None = None):
        self.cfg = cfg
        self.bag = bag
        self.keypoint_threshold = keypoint_threshold
        self.torso = TorsoScale(keypoint_threshold)
        self.facing = Facing(cfg)
        self.arms = {side: ArmTracker(side, cfg, self.facing, bag) for side in SIDES}
        self._next_id = 0
        # Decisions wait here for ``both_hands_hold`` seconds, so that a "punch"
        # from each hand at the very same moment (raising both arms, a
        # stretch) can be caught and rejected together.
        self._pending: list[tuple[float, StrikeEvent]] = []  # (decided at, event)

    def reset(self) -> None:
        self.torso.reset()
        self.facing.reset()
        self._pending.clear()
        for arm in self.arms.values():
            arm.reset()

    def face(self, sign: float) -> None:
        """Fix "forward" to the right (+1) or left (-1) of the picture, instead of learning it."""
        self.facing.fixed = 1.0 if sign > 0 else -1.0

    def interrupt(self) -> None:
        """Restart the arm tracking but keep what was learned (guard, facing).

        Used in sparring when the skeleton fed to this detector suddenly
        belonged to the other fighter and was corrected: the jump between the
        two must not look like a punch.
        """
        self._pending.clear()
        for arm in self.arms.values():
            arm._lose_track()

    def update(self, t: float, kpts: np.ndarray | None, scores: np.ndarray | None) -> DetectorOutput:
        """Feed one frame. ``kpts``/``scores`` are None when nobody is in view."""
        points: dict[str, ArmPoint | None] = {side: None for side in SIDES}
        if kpts is not None and scores is not None:
            torso = self.torso.update(kpts, scores)
            if torso is not None:
                points = dict(arm_points(kpts, scores, torso, self.keypoint_threshold))
        out = DetectorOutput(t, {})
        for side, arm in self.arms.items():
            sample, event = arm.update(t, points[side])
            out.samples[side] = sample
            if event is not None:
                self._pending.append((t, event))
        self._check_both_hands()
        ready = [e for decided, e in self._pending if t - decided >= self.cfg.both_hands_hold]
        self._pending = [(d, e) for d, e in self._pending if t - d < self.cfg.both_hands_hold]
        for event in ready:
            event.event_id = self._next_id
            self._next_id += 1
            out.events.append(event)
        return out

    def _check_both_hands(self) -> None:
        if self.cfg.both_hands_window <= 0:
            return
        counted = [e for _, e in self._pending if e.counted]
        for a in counted:
            for b in counted:
                if a.side == "left" and b.side == "right" and abs(a.t - b.t) <= self.cfg.both_hands_window:
                    for e in (a, b):
                        e.counted = False
                        e.reason = "both hands at once (not a punch)"
