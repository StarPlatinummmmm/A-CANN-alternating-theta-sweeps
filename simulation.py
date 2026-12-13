"""Head-direction and grid-cell theta sweeps, with the released straight-run convention."""

from dataclasses import dataclass
from functools import lru_cache

import brainpy as bp
import brainpy.math as bm
import numpy as np
from canns.models.basic.theta_sweep_model import DirectionCellNetwork, GridCellNetwork
from canns.task.open_loop_navigation import ActionPolicy, CustomOpenLoopNavigationTask
from canns_lib.spatial import Agent

# Network_models.py, GD_cell.input_by_conjG_new: backward offset and active HD gate.
HEADING_LAG = 1.2
HD_WEIGHT_FRACTION = 1 / 3
THETA_PERIOD_MS = 100
REFERENCE_STEPS = 4000  # Four seconds at unit speed and a 1 ms step.
SAMPLE_CLOCK = "pre-step-v1"
FREE_PATHS = ("random", "steady-exploration")


@dataclass(frozen=True)
class InputLaw:
    """Conjunctive and septal conventions varied only by validation controls."""
    lag: float = HEADING_LAG
    gate: float = HD_WEIGHT_FRACTION
    normalize: bool = True
    duplicate_endpoint: bool = True
    directional: bool = True
    hd_theta_scales: bool = True
    gc_theta_scales: bool = True


@dataclass(frozen=True)
class Condition:
    hd_noise: float = 0.05  # HD and GC noise SD from the historical speed protocol.
    gc_noise: float = 0.5
    theta_initial_phase: float = 0.0
    phase_speed_slope: float = 1 / 3  # Gain on w0 in the historical speed protocol.
    fixed_travel_distance: bool = False
    speed: float = 0.5  # gain relative to the released straight run
    hd_adaptation: float = 15.0  # mbar; effective m = mbar * tau / tau_v
    gc_adaptation: float = 10.0
    theta_hd: float = 0.28
    theta_gc: float = 0.5
    phase_offset: float = 1 / 9
    ratio: float = 1.0  # inverse grid spacing in model coordinates
    hd_connection_noise: float = 0.0
    gc_connection_noise: float = 0.0
    gc_input_base: float = 3.0
    gc_input_slope: float = 1.0
    path: str = "straight"
    turn_rate: float = -90.0  # degrees per second
    geometry: str = "hex"


@dataclass
class PrescribedPath(ActionPolicy):
    """Replay the protocol's post-movement positions on the navigation clock."""

    positions: np.ndarray

    def compute_action(self, step_idx, agent):
        return {"forced_next_position": self.positions[step_idx]}


def trajectory(condition, steps, seed):
    """Sample at 1 ms, starting after the first movement."""
    if condition.path in FREE_PATHS:
        return _navigation(condition, steps, seed)
    # Prescribed positions are identical across trial seeds. Keep the shared
    # trajectory isolated from callers that edit the returned arrays.
    return tuple(a.copy() for a in _prescribed(condition, steps, 0))


def _navigation(condition, steps, seed):
    dt = 0.001
    time = np.arange(steps) * dt
    # At unit gain each Cartesian component advances pi/1000 per model step.
    path_speed = np.full(steps, np.sqrt(2) * np.pi * condition.speed)
    heading = np.full(steps, np.pi / 4)
    path = condition.path
    if path in ("turn", "circle"):
        heading += np.deg2rad(condition.turn_rate) * time
    elif path == "v":
        heading[steps // 2 :] -= np.pi / 2
    elif path == "u":
        heading -= np.pi * np.clip((time / time[-1] - 0.35) / 0.3, 0, 1)
    elif path in ("accelerate", "decelerate"):
        ramps = np.linspace(0.4, 1.6, steps)
        path_speed *= ramps if path == "accelerate" else ramps[::-1]
    elif path != "straight" and path not in FREE_PATHS:
        raise ValueError(f"Unknown path {path}")
    # A containing arena prevents reflections on the prescribed protocols.
    half = 2 + steps * dt * path_speed.max()
    origin = np.array([half, half])
    # Match the spatial agent's speed fluctuations on free runs.
    motion = {"speed_mean": float(path_speed.mean()), "speed_std": 0.08}
    if path == "steady-exploration":
        # A persistent speed and gentle random turns illustrate successive theta cycles.
        # These are behavioral time scales (seconds) and angular velocity (rad/s).
        motion.update(
            speed_coherence_time=60.0,
            rotational_velocity_coherence_time=0.4,
            rotational_velocity_std=np.deg2rad(28),
        )
    policy = None
    if path not in FREE_PATHS:
        direction = np.stack((np.cos(heading), np.sin(heading)), axis=1)
        delta = dt * path_speed[:, None] * direction
        policy = PrescribedPath(origin + np.cumsum(delta, axis=0))

    task = CustomOpenLoopNavigationTask(
        duration=steps * dt, dt=dt, width=2 * half, height=2 * half, dx=0.1,
        start_pos=origin, rng_seed=seed, progress_bar=False, action_policy=policy,
        **motion,
    )
    if policy is None:
        # Random initialization followed by a reset consumes trajectory draws.
        task.agent = Agent(
            task.env, params=task.agent_params, init_pos=origin, rng_seed=seed,
            init_vel=path_speed[0] * np.array([np.cos(heading[0]), np.sin(heading[0])]),
        )
    # The protocol specifies integer ticks, including fractional-second runs.
    task.total_steps = steps
    task.run_steps = np.arange(steps)
    task.get_data()
    points = task.data.position
    # HD encodes the movement tangent, without orientation smoothing.
    velocity = np.diff(points, axis=0, prepend=origin[None, :]) / dt
    return (
        points - origin - np.pi,
        np.arctan2(velocity[:, 1], velocity[:, 0]),
        np.linalg.norm(velocity, axis=1) / (np.sqrt(2) * np.pi),
    )


_prescribed = lru_cache(maxsize=1)(_navigation)


class PaperHD(DirectionCellNetwork):
    def input_bump(self, heading):
        return self.A * bm.exp(
            -0.25 * bm.square(self.calculate_dist(self.x - heading) / self.a)
        )


def make_hd_ring(condition):
    # Convert the source's ring kernel denominator 2*pi*a^2 to CANNs' sqrt(2*pi)*a.
    return PaperHD(
        num=100,
        tau=10,
        tau_v=100,
        a=0.4,
        A=3,
        k=0.2,
        J0=0.8 / (np.sqrt(2 * np.pi) * 0.4),
        adaptation_strength=condition.hd_adaptation,
        noise_strength=condition.hd_noise,
        conn_noise=condition.hd_connection_noise,
    )


class PaperGrid(GridCellNetwork):
    """Specialize the paper's phase coordinates and conjunctive input, retaining CANNs integration."""

    def __init__(self, condition, law=InputLaw()):
        self.law = law
        self.square = condition.geometry == "square"
        super().__init__(
            num_dc=100,
            num_gc_x=100,
            tau=10,
            tau_v=100,
            noise_strength=condition.gc_noise,
            conn_noise=condition.gc_connection_noise,
            k=1,
            adaptation_strength=condition.gc_adaptation,
            a=0.8,
            A=5,
            J0=5,
            g=1000,
            mapping_ratio=condition.ratio,
            phase_offset=condition.phase_offset,
        )
        directions = bm.linspace(-bm.pi, bm.pi, self.num_dc, endpoint=law.duplicate_endpoint)
        self.unit_offsets = bm.stack((bm.cos(directions), bm.sin(directions)))
        self.offset_speed_slope = condition.phase_speed_slope
        self.speed_gain = bm.Variable(bm.asarray(1.0))
        self.forward = bm.Variable(bm.zeros(2))

        # The noiseless square-torus matrix is block circulant. Its first column
        # defines exactly the same recurrent sum under circular convolution.
        self.fft_recurrence = self.square and condition.gc_connection_noise == 0
        if self.fft_recurrence:
            self.spectrum = bm.fft.rfft2(self.conn_mat[:, 0].reshape(100, 100))
            self.conn_mat = None

    def update(self, position, direction_activity, theta_modulation):
        if not self.fft_recurrence:
            return super().update(position, direction_activity, theta_modulation)
        phase, location, _ = self.get_unique_activity_bump(self.r.value, position)
        self.center_phase.value = phase
        self.center_position.value = location
        drive = self.calculate_input_from_conjgc(
            position, direction_activity, theta_modulation
        )
        recurrent = bm.fft.irfft2(
            self.spectrum * bm.fft.rfft2(self.r.value.reshape(100, 100))
        )
        total = (
            recurrent.reshape(-1)
            + drive
            + self.noise_strength * bm.random.randn(self.num)
        )
        u, v = self.integral(self.u, self.v, bp.share["t"], total, bm.dt)
        self.u.value, self.v.value = bm.maximum(u, 0), v
        sq = self.u.value**2
        self.r.value = self.g * sq / (1 + self.k * sq.sum())

    def make_candidate_centers(self, spacing):
        if self.square:
            self.coor_transform = self.coor_transform_inv = bm.eye(2)
        lattice = np.arange(-16, 16)
        points = bm.asarray(
            np.stack(np.meshgrid(lattice, lattice), axis=-1).reshape(-1, 2)
        )
        return (self.coor_transform_inv @ points.T).T * spacing

    def calculate_input_from_conjgc(self, position, rates, modulation):
        shifted = position[:, None] * self.mapping_ratio + self.phase_offset * (
            1 + self.offset_speed_slope * self.speed_gain.value
        ) * ((self.unit_offsets if self.law.directional else bm.zeros_like(self.unit_offsets)) - self.law.lag * self.forward[:, None])
        # Eq. 9 adds w to phase. Map only the animal position through the spacing ratio.
        phases = (self.coor_transform @ shifted + bm.pi) % (2 * bm.pi) - bm.pi
        weights = bm.where(rates > bm.max(rates) * self.law.gate, rates, 0)
        if self.law.normalize:
            weights = weights / bm.maximum(weights.sum(), 1e-30)
        # The square-torus Gaussian factors exactly into independent x and y kernels.
        if self.square:
            bins = self.x_grid[: self.num_gc_1side]
            dx = self.handle_periodic_condition(bins[None, :] - phases[0, :, None])
            dy = self.handle_periodic_condition(bins[None, :] - phases[1, :, None])
            gx = bm.exp(-0.25 * (dx / self.a) ** 2)
            gy = bm.exp(-0.25 * (dy / self.a) ** 2)
            drive = ((weights[:, None] * gy).T @ gx).reshape(-1)
        else:
            delta = self.handle_periodic_condition(
                self.value_grid[None, :, :] - phases.T[:, None, :]
            )
            physical = delta @ self.coor_transform_inv.T
            drive = weights @ bm.exp(-0.25 * bm.sum(physical**2, axis=-1) / self.a**2)
        return self.A * modulation * drive


def _build_trial(condition, law, record_grid):
    """Compile one coupled scan for trials with the same circuit and readouts."""
    grid = PaperGrid(condition, law)
    hd = make_hd_ring(condition)

    def step(i, pos, angle, speed):
        # CANNs decodes the incoming population. Keep those same rates for export;
        # the grid still receives the updated HD signal in the released coupling order.
        hd_before, grid_before = hd.r.value, grid.r.value
        theta = bm.cos(
            2 * bm.pi * (i % THETA_PERIOD_MS) / THETA_PERIOD_MS
            + condition.theta_initial_phase
        )
        hd.step_run(i, angle, 1 + condition.theta_hd * (speed if law.hd_theta_scales else 1.) * theta)
        grid.speed_gain.value = speed
        grid.forward.value = bm.stack((bm.cos(angle), bm.sin(angle)))
        # Eq. 10 specifies the speed-dependent input amplitude; grid.A supplies the native scale.
        gc_gain = (
            (1 + condition.theta_gc * (speed if law.gc_theta_scales else 1.) * theta)
            * (condition.gc_input_base + condition.gc_input_slope * speed)
            / grid.A
        )
        grid.step_run(i, pos, hd.r.value, gc_gain)
        readouts = (
            hd.center.value[0],
            grid.center_position.value,
            grid.center_phase.value,
            hd_before,
            grid_before.max(),
            grid_before[::2500],
        )

        return (*readouts, grid_before) if record_grid else readouts

    @bm.jit
    def integrate(clock, xy, heading, gain):
        # Only the membrane, adaptation and rates carry state across steps.
        # All decoded coordinates and cue variables are overwritten by step.
        for layer in (hd, grid):
            layer.u[:] = 0.
            layer.v[:] = 0.
            layer.r[:] = 0.
        return bm.for_loop(step, (clock, xy, heading, gain))

    return integrate


# Protocols run seeds consecutively. Keep only the current large grid in memory.
_shared_trial = lru_cache(maxsize=1)(_build_trial)


def run(condition, steps=None, seed=0, *, record_grid=False, law=InputLaw(), motion=None):
    """Optionally retain full grid rates for short decoder regression runs."""
    if steps is None:
        steps = (
            int(REFERENCE_STEPS / condition.speed)
            if condition.fixed_travel_distance
            else REFERENCE_STEPS
        )
    bm.set_dt(1.0)
    np.random.seed(seed)
    bm.random.seed(seed)
    if motion is None:
        xy, heading, gain = trajectory(condition, steps, seed)
    else:
        xy, heading, gain = map(np.asarray, motion)
        if xy.shape != (steps, 2) or heading.shape != (steps,) or gain.shape != (steps,):
            raise ValueError("Behavior requires aligned 1-ms positions, headings and speed gains")
        if not all(np.isfinite(x).all() for x in (xy, heading, gain)) or np.any(gain < 0):
            raise ValueError("Replay kinematics must be finite and speed nonnegative")
    # Connection disorder is sampled at construction and belongs to one seed.
    disordered = condition.hd_connection_noise or condition.gc_connection_noise
    factory = _build_trial if disordered else _shared_trial
    integrate = factory(condition, law, record_grid)
    signals = integrate(np.arange(steps), xy, heading, gain)
    names = ["internal_hd", "decoded", "phase", "hd_rates", "gc_peak", "gc_examples"]
    if record_grid:
        names.append("grid_rates")
    result = dict(zip(names, map(np.asarray, signals)))
    if any(not np.isfinite(a).all() for a in result.values()):
        raise ArithmeticError("Non-finite model readout")
    return dict(xy=xy, heading=heading, speed_gain=gain, **result)
