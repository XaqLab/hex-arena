from pathlib import Path
import pickle
import numpy as np
from scipy.special import softmax
from gymnasium.spaces import Discrete, Dict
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

    def reset(self, seed: int|None = None) -> None:
        r"""Resets the agent state."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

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

    def get_state(self) -> dict[str, int]:
        r"""Returns the agent state."""
        state = {k: getattr(self, k) for k in self.state_space.keys()}
        return state

    def set_state(self, state: dict[str, int]) -> None:
        r"""Sets the agent state."""
        for k in self.state_space.keys():
            setattr(self, k, state[k])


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
    arena_resol:
        Resolution of the arena.
    joystick_resol:
        Resolution of a virtual arena for discretizing joystick controls.
    move_price:
        Movement cost of the outer ring of joystick controls. The cost decreases
        linearly to 0 towards the center.

    """

    pos: int    # position of the agent in the arena, [0, n_tiles)

    def __init__(self,
        *,
        arena_resol: int = 2,
        joystick_resol: int = 1,
        move_price: float = 1.0,
        move_probs: Path|str|Array|None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        assert arena_resol%2==0, "'arena_resol' should be an even number."
        self.arena_resol = arena_resol
        self.joystick_resol = joystick_resol
        self.move_price = move_price
        self.arena = Arena(self.arena_resol)
        self.joystick = Arena(self.joystick_resol)
        self.n_boxes = self.arena.n_boxes
        self.move_probs = self.get_move_probs(move_probs)

        self.state_space = Dict({
            'pos': Discrete(self.arena.n_tiles),
        })
        self.param_bounds.update({
            'move_price': (0, np.inf),
        })

    def __str__(self) -> str:
        arena_str = str(self.arena)
        arena_str = arena_str[0].lower()+arena_str[1:]
        return f"Agent in {arena_str}"

    @property
    def spec(self) -> dict:
        spec = super().spec
        spec.update({
            '_target_': 'hexarena.agent.ArenaAgent',
            'move_price': self.move_price,
        })
        return spec

    def reset(self, seed: int|None = None) -> None:
        super().reset(seed)
        self.pos = 0

    def get_move_probs(self, move_probs: Path|str|Array|None = None) -> Array:
        shape = (self.arena.n_tiles, self.joystick.n_tiles, self.arena.n_tiles)
        if move_probs is None:
            move_probs = np.empty(shape)
            for i in range(shape[0]):
                for a in range(shape[1]):
                    xy = np.array(self.arena.anchors[i])+np.array(self.joystick.anchors[a])/self.arena_resol
                    d2 = ((np.array(self.arena.anchors)-xy)**2).sum(axis=1)
                    logits = -d2*self.arena_resol**2
                    move_probs[i, a] = softmax(logits)
        else:
            if isinstance(move_probs, Path|str):
                with open(move_probs, 'rb') as f:
                    move_probs = pickle.load(f)['probs']
            assert move_probs.shape==shape and np.all(move_probs>=0)
            move_probs /= move_probs.sum(axis=2, keepdims=True)
        return move_probs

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

    def move(self, control: int) -> float:
        r"""Moves to new position.

        Returns
        -------
        move_cost:
            Movement cost determined by `control`.

        """
        self.pos = self.rng.choice(self.arena.n_tiles, p=self.move_probs[self.pos, control])
        move_cost = self.move_price*float((np.array(self.joystick.anchors[control])**2).sum()**0.5)
        return move_cost
