import numpy as np
from collections.abc import Iterable
from gymnasium.spaces import Discrete, Dict
from jarvis.config import Config
from jarvis.utils import cls_name

from .arena import Arena
from .alias import Array, EnvParam


class BaseAgent:
    r"""Base class for the agent.

    The agent can push the box for food and look at color cue.

    Args
    ----
    time_cost:
        Cost of each time step. Usually non-negative to encourage engagement.
    push_cost:
        Cost of pushing the button to open the food box.
    vis_field:
        A number in (0, 1] specifying the size of visual field for integrating
        color cues. For example `integrate_area=0.5` means a random patch of
        size 0.5x0.5 on the monitor is integrated to get the mean color. If
        ``None``, the monkey will not have visual observation.

    """

    def __init__(self,
        *,
        time_cost: float = 0.,
        push_cost: float = 0.,
        vis_field: float|None = 0.8,
    ):
        self.time_cost = time_cost
        self.push_cost = push_cost
        self.vis_field = vis_field

        self.state_space = Dict({})
        self.rng = np.random.default_rng()

        self.param_bounds = {
            'time_cost': (0, np.inf),
            'push_cost': (0, np.inf),
        }

    def __str__(self) -> str:
        return "Agent with push cost {:g}".format(self.push_cost)

    def __repr__(self) -> str:
        return "{}({})".format(self.__class__.__name__, ', '.join([
            f'{k}={v}' for k, v in self.spec.items() if k!='_target_'
        ]))

    @property
    def spec(self) -> dict:
        return {
            '_target_': cls_name(self),
            'time_cost': self.time_cost,
            'push_cost': self.push_cost,
            'vis_field': self.vis_field,
        }

    def reset(self) -> None:
        ...

    def interact(self, push: bool) -> float:
        r"""Monkey acts for one step.

        Args
        ----
        push:
            Whether the monkey pushes the food box.

        Returns
        -------
        reward:
            Endogenous reward to the monkey, i.e. the summation of time cost and
            push cost.

        """
        reward = -self.time_cost
        if push:
            reward -= self.push_cost
        return reward

    def look(self, colors: Array) -> tuple[float, float]:
        r"""Returns the observation when looking at a color cue array.

        Args
        ----
        colors: (height, width)
            The color cue array with values in a periodic range [0, 1).

        Returns
        -------
        x, y:
            2D representation of circular mean of a random crop of `colors`, in
            range [-1, 1].

        """
        H, W = colors.shape
        h = int(np.ceil(self.vis_field*H))
        w = int(np.ceil(self.vis_field*W))
        i = self.rng.choice(H-h)
        j = self.rng.choice(W-w)
        vals = colors[i:i+h, j:j+w]
        x = np.cos(2*np.pi*vals).mean().item()
        y = np.sin(2*np.pi*vals).mean().item()
        return x, y

    @property
    def param_names(self) -> list[str]:
        return sorted(self.param_bounds.keys())

    def get_param(self) -> EnvParam:
        r"""Returns monkey parameters."""
        param = np.array([getattr(self, param_name) for param_name in self.param_names])
        return param

    def set_param(self, param) -> None:
        r"""Sets monkey parameters."""
        for i, param_name in enumerate(self.param_names):
            setattr(self, param_name, float(param[i]))

    def get_state(self) -> dict:
        return {}

    def set_state(self, state: dict) -> None:
        assert len(state)==0


class BanditAgent(BaseAgent):
    r"""Class for an agent doing multi-arm bandit task.

    Args
    ----
    n_boxes:
        Number of food boxes.

    """

    def __init__(self,
        *,
        n_boxes: int = 3,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.n_boxes = n_boxes
        self.action_space = Discrete(n_boxes+1)

    @property
    def spec(self) -> dict:
        spec = super().spec
        spec.update({
            'n_boxes': self.n_boxes,
        })
        return spec


class ArenaAgent(BaseAgent):
    r"""Class for an agent in an arena.

    Args
    ----
    arena:
        The arena in which the agent performs the task. The radius of the arena
        circumcircle is 1.

    """

    pos_now: int    # position of the agent in the arena, [0, n_tiles)
    pos_last: int   # last position of the agent in the arena

    def __init__(self,
        arena: Arena|dict|None = None,
        *,
        turn_price: float = 0.1,
        move_price: float = 1.0,
        vel_max: float = 1.,
        center_cost: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if arena is None or isinstance(arena, dict):
            arena = Config(arena)
            arena._target_ = 'hexarena.arena.Arena'
            arena = arena.instantiate()
        self.arena: Arena = arena
        self.turn_price = turn_price
        self.move_price = move_price
        self.vel_max = vel_max
        self.center_cost = center_cost

        self.state_space = Dict({
            'pos_now': Discrete(self.arena.n_tiles),
            'pos_last': Discrete(self.arena.n_tiles),
        })
        self.action_space = Discrete(self.arena.n_tiles+self.arena.n_boxes) # (push, move)
        self.param_bounds.update({
            'turn_price': (0, np.inf),
            'move_price': (0, np.inf),
            'center_cost': (0, np.inf),
        })

        rs = (np.array(self.arena.anchors)**2).sum(axis=1)**0.5
        self.stay_costs = self.center_cost*(1-rs)

    def __str__(self) -> str:
        arena_str = str(self.arena)
        arena_str = arena_str[0].lower()+arena_str[1:]
        return f"Agent in {arena_str}"

    @property
    def spec(self) -> dict:
        spec = super().spec
        spec.update({
            '_target_': 'hexarena.agent.ArenaAgent',
            'turn_price': self.turn_price,
            'move_price': self.move_price,
            'center_cost': self.center_cost,
        })
        return spec

    def reset(self, seed: int|None = None) -> None:
        r"""Resets the agent state.

        Put the monkey on the outer region randomly.

        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.pos_now = self.rng.choice(self.arena.n_tiles)
        self.pos_last = self.pos_now

    def get_state(self) -> dict[str, int]:
        r"""Returns the agent state."""
        state = {k: getattr(self, k) for k in self.state_space.keys()}
        return state

    def set_state(self, state: dict[str, int]) -> None:
        r"""Sets the agent state."""
        for k in self.state_space.keys():
            setattr(self, k, state[k])

    def _direction(self, end: int, start: int) -> float|None:
        if end==start:
            theta = None
        else:
            dx, dy = np.array(self.arena.anchors[end])-np.array(self.arena.anchors[start])
            theta = np.arctan2(dy, dx)
        return theta

    def decode_action(self, action: int) -> tuple[bool, int]:
        r"""Decodes action integer to interpretable variables.

        Args
        ----
        action:
            An integer in `[0, n_tiles+n_boxes)`. `action<n_tiles` means moving
            without pushing, and `action>=n_tiles` means pushing one of the
            boxes.

        Returns
        -------
        push:
            Whether to push the button of food box.
        move:
            An integer in `[0, n_tiles)` for the desired tile of moving to. If
            `push` is ``True``, `move` has to be the position of one box.

        """
        action = int(action)
        if action<self.arena.n_tiles:
            push = False
            move = action
        else:
            push = True
            move = self.arena.boxes[action-self.arena.n_tiles]
        return push, move

    def encode_action(self, push: bool, move: int) -> int:
        r"""Returns action index given interpretable variables.

        Args
        ----
        push, move:
            See `decode_action` for more details.

        Returns
        -------
        action:
            See `decode_action` for more details.

        """
        if push:
            b_idx = self.arena.boxes.index(move)
            action = self.arena.n_tiles+b_idx
        else:
            action = move
        return action

    def interact(self, push: bool, move: int) -> float:
        r"""Monkey acts for one step.

        Args
        ----
        push, move:
            See `decode_action` for more details.

        Returns
        -------
        reward:
            Endogenous reward to the agent, i.e. the summation of time cost,
            push cost, turning cost, moving cost and staying cost. Typically a
            negative number.

        """
        # time cost and push cost
        reward = super().interact(push)
        pos_next = move
        # TODO compute turning cost
        dr_0 = np.array(self.arena.anchors[self.pos_now])-np.array(self.arena.anchors[self.pos_last])
        theta_0 = np.arctan2(dr_0[1], dr_0[0]) if np.any(dr_0!=0) else None
        dr_1 = np.array(self.arena.anchors[pos_next])-np.array(self.arena.anchors[self.pos_now])
        theta_1 = np.arctan2(dr_1[1], dr_1[0]) if np.any(dr_1!=0) else None
        if not (theta_0 is None or theta_1 is None):
            delta = np.mod(theta_0-theta_1+np.pi, 2*np.pi)-np.pi
            delta = np.abs(delta)/np.pi
            reward -= self.turn_price*delta
        # compute moving cost
        reward -= self.move_price*((dr_1**2).sum()/self.vel_max**2)**2
        # staying cost
        reward -= self.stay_costs[pos_next]

        self.pos_last = self.pos_now
        self.pos_now = pos_next
        return float(reward)
