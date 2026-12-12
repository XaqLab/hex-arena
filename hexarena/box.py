import numpy as np
from scipy import stats
from gymnasium.spaces import Discrete, Box, Dict
from jarvis.utils import cls_name

from .alias import Array, EnvParam
from .color import get_cue_array


class FoodBox:
    r"""Base class for a food box with 2D color cue.

    Args
    ----
    tau:
        Box quality, i.e., the expected value of drawn interval.
    alpha:
        Shape parameter of the gamma distribution.
    dt:
        Time step size for temporal discretization, in seconds.
    reward:
        Reward value of food, not considered as a parameter.
    kappa:
        Non-negative float for stimulus reliability, see `.color.get_cue_movie`
        for more details.
    resol:
        Color cue array resolution, `(height, width)`. If ``None``, color array
        will not be generated.

    """

    drawn: float    # reward time drawn from gamma distribution
    timer: float    # time since last push

    pos: int|None = None    # position on arena

    def __init__(self,
        tau: float,
        alpha: float = 1.,
        *,
        cue_type: str = 'qual',
        dt: float = 1.,
        reward: float = 10.,
        kappa: float = 0.1,
        resol: tuple[int, int]|None = (128, 96),
    ):
        self.tau = tau
        self.alpha = alpha
        assert cue_type in ['qual', 'avail']
        self.cue_type = cue_type
        self.dt = dt
        self.reward = reward

        self.kappa = kappa
        self.resol = resol

        self.state_space = Dict({
            'drawn': Box(0, np.inf, shape=()),
            'timer': Box(0, np.inf, shape=()),
        })
        self.rng = np.random.default_rng()

        self.param_bounds = {
            'tau': (0, np.inf),
            'alpha': (0, np.inf),
            'kappa': (0, np.inf),
        }

    def __repr__(self) -> str:
        r_strs = [f'{key}={val}' for key, val in self.spec.items() if key!='_target_']
        return "{}({})".format(self.__class__.__name__, ', '.join(r_strs))

    @property
    def spec(self) -> dict:
        return {
            '_target_': cls_name(self),
            'tau': self.tau, 'alpha': self.alpha,
            'dt': self.dt, 'reward': self.reward,
            'kappa': self.kappa, 'resol': self.resol,
        }

    @property
    def tau(self) -> float:
        return self._tau
    @tau.setter
    def tau(self, val):
        self._tau = float(val)

    @property
    def alpha(self) -> float:
        return self._alpha
    @alpha.setter
    def alpha(self, val):
        self._alpha = float(val)

    @property
    def kappa(self) -> float:
        return self._kappa
    @kappa.setter
    def kappa(self, val):
        self._kappa = float(val)

    @property
    def param_names(self) -> list[str]:
        return sorted(self.param_bounds.keys())

    def get_param(self) -> EnvParam:
        r"""Returns box parameters."""
        param = np.array([getattr(self, param_name) for param_name in self.param_names])
        return param

    def set_param(self, param) -> None:
        r"""Sets box parameters."""
        for i, param_name in enumerate(self.param_names):
            setattr(self, param_name, param[i])

    def get_state(self) -> dict[str, int]:
        r"""Returns the agent state."""
        state = {k: getattr(self, k) for k in self.state_space.keys()}
        return state

    def set_state(self, state: dict[str, int]) -> None:
        r"""Sets the agent state."""
        for k in self.state_space.keys():
            setattr(self, k, state[k])

    def render(self) -> None:
        if self.resol is None:
            self.colors = None
        else:
            self.colors = get_cue_array(self.cue, size=self.resol, kappa=self.kappa, rng=self.rng)

    @property
    def food(self) -> bool:
        r"""Returns food status."""
        return self.timer>=self.drawn

    @property
    def cue(self) -> float:
        r"""Returns color cue value."""
        if self.cue_type=='qual': # quality cue
            return stats.gamma.cdf(self.timer, self.alpha, scale=self.tau/self.alpha).item()
        if self.cue=='avail':
            return min(self.timer/self.drawn, 1.)

    def draw(self) -> float:
        return self.rng.gamma(self.alpha, self.tau/self.alpha)

    def reset(self, seed: int|None = None) -> None:
        r"""Resets box state.

        Args
        ----
        seed:
            If provided, reset the random number generator.

        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.drawn = self.draw()
        self.timer = 0.
        self.render()

    def step(self, push: bool) -> float:
        r"""Updates box state.

        Args
        ----
        push:
            Whether to push the button to open the box.

        Returns
        -------
        reward:
            Food reward from the box. Action costs are not considered here.

        """
        reward = self.reward if push and self.food else 0.
        if push:
            self.reset()
        else:
            self.timer += self.dt
            self.render()
        return reward

    def extract_states(self, n_steps: int, push_t: Array, drawns: Array):
        r"""Returns box states for each time step.

        Args
        ----
        n_steps:
            Number time steps of an episode.
        push_t: float, `(n_pushes,)`
            Time of each push actions.
        drawns: float, `(n_pushes+1,)`
            Drawn reward intervals after each push. The first value is at
            episode reset.

        Returns
        -------
        states:
            Box state at each time step, with the push action assumed to happen
            at the end of each step.

        """
        self.drawn, self.timer = float(drawns[0]), 0.
        states = [self.get_state()]
        k = 0 # index of next push
        for i in range(n_steps):
            while k<len(push_t) and push_t[k]<=i*self.dt:
                self.drawn = float(drawns[k+1])
                self.timer = -self.dt # offset
                k += 1
            self.timer += self.dt
            states.append(self.get_state())
        return states
