import warnings
import numpy as np
from math import factorial
from collections.abc import Sequence
from gymnasium import Env
from gymnasium.spaces import Discrete, Box, Dict
from jarvis.config import Config
from jarvis.utils import cls_name
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from collections.abc import Sequence

from .arena import Arena, discretize_trajectory
from .agent import BaseAgent, BanditAgent, ArenaAgent
from .box import FoodBox
from .color import get_cmap, get_cue_array
from .alias import EnvParam, Figure, Axes, Artist, Array


class BaseForagingEnv(Env):
    r"""Base class for a foraging environment with multiple boxes.

    The environment contains three food boxes each with its own dynamics, the
    agent needs to push the button to open a box for food. Optionally, color
    cues are displayed on the boxes.

    Args
    ----
    taus:
        Box qualities, i.e., the expected values of reward interval in seconds.
        Lower value indicates a better box.
    boxes:
        The food boxes or a list of dictionaries to specify them. Box qualities
        are overwritten by `taus`.
    dt:
        Time step size, in seconds.
    shuffle_box:
        Whether boxes are shuffled at the beginning of an episode.
    use_vision:
        Whether color cue is available to the agent.

    """

    agent: BaseAgent

    def __init__(self,
        taus: Sequence[float],
        *,
        boxes: list[FoodBox|dict|None]|dict|None = None,
        dt: float = 1.,
        shuffle_box: bool = True,
        use_vision: bool = False,
    ):
        self.n_boxes = len(taus)
        self.taus = [float(tau) for tau in taus]
        self.dt = dt
        self.shuffle_box = shuffle_box
        self.use_vision = use_vision

        if isinstance(boxes, list):
            assert len(boxes)==self.n_boxes
        else:
            boxes = [Config(boxes) for _ in range(self.n_boxes)]
        self.boxes: list[FoodBox] = []
        for i in range(self.n_boxes):
            if isinstance(boxes[i], FoodBox):
                box = boxes[i]
                box.tau = self.taus[i]
                box.dt = self.dt
            else:
                box = Config(boxes[i]).fill({'_target_': 'hexarena.box.FoodBox'})
                box.update({'tau': self.taus[i], 'dt': self.dt})
                box: FoodBox = box.instantiate()
            if not use_vision:
                box.resol = None
            self.boxes.append(box)

        self.env_space = Dict({
            f'box_{i}': self.boxes[i].state_space for i in range(self.n_boxes)
        })
        if shuffle_box:
            self.env_space.spaces.update({
                'permutation': Discrete(factorial(self.n_boxes)), # index of box order
            })
            self.permutation: int

        self.obs_space: Dict = Dict({'rewarded': Discrete(2)})
        self.rewarded: bool
        if use_vision:
            self.obs_space.spaces.update({
                'seen': Box(-np.inf, np.inf, shape=(2,)), # polar coordinates of seen color
            })
            self.seen: tuple[int, int]
        self.rng = np.random.default_rng()

    @property
    def shuffle_box(self) -> bool:
        return self._shuffle_box

    @shuffle_box.setter
    def shuffle_box(self, val: bool):
        self._shuffle_box = bool(val)
        if self._shuffle_box:
            self.taus = sorted(self.taus)

    def __repr__(self) -> str:
        r_strs = [f'{key}={val}' for key, val in self.spec.items() if key!='_target_']
        return "{}({})".format(self.__class__.__name__, ', '.join(r_strs))

    @property
    def spec(self) -> dict:
        return {
            '_target_': cls_name(self),
            'taus': self.taus, 'dt': self.dt,
            'shuffle_box': self.shuffle_box, 'use_vision': self.use_vision,
        }

    @property
    def observation_space(self) -> Dict:
        return Dict({
            **self.agt_space, **self.obs_space,
        })

    def get_agt_state(self) -> tuple[int, int]:
        return self.agent.get_state()

    def set_agt_state(self, state: tuple[int, int]) -> None:
        self.agent.set_state(state)

    def get_env_state(self) -> dict:
        state = {
            f'box_{i}': self.boxes[i].get_state() for i in range(self.n_boxes)
        }
        if self.shuffle_box:
            state['permutation'] = self.permutation
        return state

    def set_env_state(self, state: dict) -> None:
        for i in range(self.n_boxes):
            self.boxes[i].set_state(state[f'box_{i}'])
        if self.shuffle_box:
            self.permutation = state['permutation']
            self.reorder_boxes()

    def get_obs(self) -> dict:
        r"""Returns observation of environment.

        Returns
        -------
        obs:
            A dictionary with keys:
            - 'rewarded': binary variable of whether rewarded or not.

        """
        obs = {'rewarded': int(self.rewarded)}
        if self.use_vision:
            obs.update({'seen': self.seen})
        return obs

    def _get_observation_and_info(self) -> tuple[dict, dict]:
        r"""Returns observation and info for Gymnasium API.

        The method should be called at the end of `reset` or `step`.

        Args
        ----
        rewarded:
            Whether the monkey is rewarded, see `get_obs` for more details.

        Returns
        -------
        observation:
            The observation combining both monkey state and its observation on
            the environment. See `BaseMonkey.get_state` and `get_obs` for more
            details.
        info:
            A dictionary containing POMDP related information, with keys:
            - 'agt_state': the monkey state.
            - 'env_state': the states of food boxes, see `get_env_state` for
            more details.
            - 'obs': observation of environment, see `get_obs` for more details.
            - 'colors': array of shape `(n_boxes, h, w)` for color patterns on
            all boxes.

        """
        agt_state = self.get_agt_state()
        env_state = self.get_env_state()
        obs = self.get_obs()
        observation = {**agt_state, **obs}
        info = {
            'agt_state': agt_state, 'env_state': env_state, 'obs': obs,
        }
        if self.use_vision:
            info['colors'] = np.stack([box.colors for box in self.boxes])
        return observation, info

    def get_param(self) -> EnvParam:
        param = [*self.taus]
        for param_name in self.boxes[0].param_names:
            if param_name!='tau':
                param.append(getattr(self.boxes[0], param_name))
        param += [*self.agent.get_param()]
        return np.array(param)

    def set_param(self, param) -> None:
        self.taus = np.array(param[:self.n_boxes])
        k = self.n_boxes
        for param_name in self.boxes[0].param_names:
            if param_name!='tau':
                for box in self.boxes:
                    setattr(box, param_name, param[k])
                k += 1
        self.agent.set_param(param[k:])

    @staticmethod
    def _idx2perm(k: int, n: int) -> list[int]:
        items = list(range(n))
        order = []
        for i in range(n-1, -1, -1):
            fact = factorial(i)
            idx, k = divmod(k, fact)
            order.append(items.pop(idx))
        return order

    def reorder_boxes(self) -> None:
        r"""Reorder boxes according to current permutation."""
        order = self._idx2perm(self.permutation, self.n_boxes)
        for i, box in enumerate(self.boxes):
            box.tau = self.taus[order[i]]

    SEEN_NULL = (0., 0.)
    def reset(self, seed: int|None = None, options: dict|None = None) -> tuple[dict, dict]:
        r"""Resets environment."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.shuffle_box:
            self.permutation = self.rng.choice(factorial(self.n_boxes))
            self.reorder_boxes()
        for box in self.boxes:
            box.rng = self.rng
            box.reset()
        self.agent.rng = self.rng
        self.agent.reset()
        self.rewarded = False
        if self.use_vision:
            self.seen = self.SEEN_NULL
        observation, info = self._get_observation_and_info() # no reward at reset
        return observation, info

    def decode_action(self, action: int) -> dict[str, int]:
        r"""Decodes integer action to intepretable variables.

        Returns
        -------
        A dictionary with keys:
        'push': int
            Value in {0, ..., n_boxes} for the pushed box index, 'n_boxes' means
            no box is pushed.
        'look': int, optional
            Value in {0, ..., n_boxes} for the looked at box index, 'n_boxes'
            means no box in sight.

        """
        raise NotImplementedError

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        reward = -self.agent.time_cost
        _action = self.decode_action(action)
        self.rewarded = False
        for i in range(self.n_boxes):
            _reward = self.boxes[i].step(_action['push']==i)
            reward += _reward
            self.rewarded |= _reward>0
        if self.use_vision:
            look = _action['look']
            if look==self.n_boxes:
                self.seen = (0., 0.)
            else:
                self.seen = self.agent.look(self.boxes[look].colors)
        observation, info = self._get_observation_and_info()
        return observation, reward, False, False, info

    def convert_block_data(self, block_data: dict):
        r"""Converts raw experiment data to an episode.

        Args
        ----
        block_data:
            One block of raw data loaded by `utils.load_block_data`.

        """
        env_states = self.extract_env_states(block_data)
        agt_states = self.extract_agt_states(block_data)
        obss = self.extract_obss(block_data)
        actions = self.extract_actions(block_data)
        return env_states, agt_states, obss, actions

    def extract_n_steps(self, block_data: dict) -> int:
        n_steps = int(np.floor((block_data['t'].max()-block_data['t'].min())/self.dt))
        return n_steps

    def extract_env_states(self, block_data: dict):
        r"""Extracts environment states from raw data."""
        if self.shuffle_box:
            for permutation in range(factorial(self.n_boxes)):
                order = self._idx2perm(permutation, self.n_boxes)
                if np.all(np.sort(block_data['taus'])[order]==block_data['taus']):
                    break
        n_steps = self.extract_n_steps(block_data)
        box_states = [self.boxes[i].extract_states(
            n_steps, block_data['push_t'][block_data['push_idx']==i]-block_data['t'].min(),
            block_data['intervals'][i],
        ) for i in range(self.n_boxes)]
        env_states = []
        for k in range(n_steps+1):
            env_state = {f'box_{i}': box_states[i][k] for i in range(self.n_boxes)}
            if self.shuffle_box:
                env_state.update({'permutation': permutation})
            env_states.append(env_state)
        return env_states

    def extract_vision(self, block_data: dict):
        t = block_data['t']
        cues = block_data['cues']
        _, looks = self.extract_pushes_and_looks(block_data)
        seens = [self.SEEN_NULL]
        for i, look in enumerate(looks):
            if look<self.n_boxes:
                cue = cues[t>=i*self.dt][0, look]
                seens.append(self.agent.look(get_cue_array(
                    cue, size=self.boxes[look].resol, kappa=self.boxes[look].kappa,
                )))
            else:
                seens.append(self.SEEN_NULL)
        return seens

    def extract_pushes(self, block_data: dict) -> Array:
        r"""Extracts indices of the box pushed.

        Returns
        -------
        pushes: int, `(n_steps,)`
            Indices of the boxes, where value 'n_boxes' represents no box is
            pushed.

        """
        n_steps = self.extract_n_steps(block_data)
        push_t = block_data['push_t']-block_data['t'].min()
        push_idx = block_data['push_idx']
        pushes = []
        for i in range(n_steps):
            mask = (push_t>=i*self.dt)&(push_t<(i+1)*self.dt)
            if np.any(mask):
                if len(np.unique(push_idx[mask]))>1:
                    warnings.warn("Interaction with multiple boxes detected in ({:.1f}, {:.1f}) sec.".format(
                        i*self.dt, (i+1)*self.dt,
                    ))
                pushes.append(push_idx[mask][-1])
            else:
                pushes.append(self.n_boxes)
        pushes = np.array(pushes).astype(int)
        return pushes

    def extract_looks(self, block_data: dict) -> Array:
        r"""Extracts indices of the box looked at.

        A size 2 arena is used to discretize gaze data temporarily.

        Returns
        -------
        looks: int, `(n_steps,)`
            Indices of the boxes, where value 'n_boxes' represents no box is in
            sight.

        """
        resol = 2
        arena = Arena(resol)
        pos_idxs = discretize_trajectory(
            block_data['t'], block_data['gaze_xyz'][:, :2], resol=resol,
            radius=block_data['radius'], edges=False, dt=self.dt,
        )
        looks = []
        for pos_idx in pos_idxs:
            if pos_idx in arena.boxes:
                looks.append(arena.boxes.index(pos_idx))
            else:
                looks.append(self.n_boxes)
        looks = np.array(looks).astype(int)
        return looks

    def extract_pushes_and_looks(self, block_data: dict) -> tuple[Array, Array]:
        r"""Extracts indices of boxes pushed and looked at.

        Eye movement is forced to be on the box if it is pushed.

        """
        pushes = self.extract_pushes(block_data)
        looks = self.extract_looks(block_data)
        mask = pushes<self.n_boxes
        looks[mask] = pushes[mask]
        return pushes, looks

    def extract_obss(self, block_data: dict):
        n_steps = self.extract_n_steps(block_data)
        push_t = block_data['push_t']-block_data['t'].min()
        push_flag = block_data['push_flag']
        obss = [{'rewarded': False}]
        for i in range(n_steps):
            mask = (push_t>=i*self.dt)&(push_t<(i+1)*self.dt)
            obss.append({'rewarded': bool(np.any(mask) and np.any(push_flag[mask]))})
        if self.use_vision:
            seens = self.extract_vision(block_data)
            for i in range(n_steps+1):
                obss[i].update({'seen': seens[i]})
        return obss

    def extract_actions(self, block_data: dict):
        raise NotImplementedError


class BanditForagingEnv(BaseForagingEnv):
    r"""Foraging environment similar to multi-armed bandit problem.

    The monkey chooses to push one of the boxes or not push at each time step.

    """

    def __init__(self,
        taus: Sequence[float],
        agent: BanditAgent|None = None,
        **kwargs,
    ):
        super().__init__(taus, **kwargs)
        if isinstance(agent, BanditAgent):
            assert agent.n_boxes==self.n_boxes
        else:
            agent = Config(agent).fill({'_target_': 'hexarena.agent.BanditAgent'})
            agent.update({'n_boxes': self.n_boxes})
            agent = agent.instantiate()
        self.agent: BanditAgent = agent
        self.agt_space = Dict({})
        if self.use_vision:
            # {0, ..., n_boxes-1} for 'push', the rest for 'look'
            self.action_space = Discrete(2*self.n_boxes+1)
        else:
            # {0, ..., n_boxes-1} for 'push', the last for 'wait'
            self.action_space = Discrete(self.n_boxes+1)

    def decode_action(self, action: int) -> dict[str, int]:
        action = int(action)
        if self.use_vision:
            push = action if action<self.n_boxes else self.n_boxes
            look = action if action<self.n_boxes else action-self.n_boxes
            return {'push': push, 'look': look}
        else:
            return {'push': action}

    def extract_agt_states(self, block_data):
        n_steps = self.extract_n_steps(block_data)
        agt_states = [{} for _ in range(n_steps+1)]
        return agt_states

    def extract_actions(self, block_data: dict) -> Array:
        pushes, looks = self.extract_pushes_and_looks(block_data)
        if self.use_vision:
            actions = looks+self.n_boxes
            actions[pushes<self.n_boxes] = pushes[pushes<self.n_boxes]
        else:
            actions = pushes
        return actions


class ArenaForagingEnv(BaseForagingEnv):
    r"""Foraging environment in a hexagonal arena.

    Three food boxes are installed on the walls of a hexagonal arena, and the
    monkey needs to move inside the arena to get close to one of the boxes. When
    the monkey looks at one of the box, it gets the color cue of it.

    """

    def __init__(self,
        taus: Sequence[float],
        agent: ArenaAgent|None = None,
        **kwargs,
    ):
        super().__init__(taus, **kwargs)
        if not isinstance(agent, ArenaAgent):
            agent = Config(agent).fill({'_target_': 'hexarena.agent.ArenaAgent'})
            agent = agent.instantiate()
        assert agent.n_boxes==self.n_boxes
        self.agent: ArenaAgent = agent
        self.agt_space = self.agent.state_space
        self.arena = self.agent.arena

        for i in range(self.n_boxes):
            self.boxes[i].pos = self.arena.boxes[i]
        if self.use_vision:
            # {0, ..., n_controls*(n_boxes+1)-1} for ('control' and 'look'), the last for 'push'
            self.action_space = Discrete(self.n_controls*(self.n_boxes+1)+1)
        else:
            # {0, ..., n_controls-1} for 'control', the last for 'push'
            self.action_space = Discrete(self.n_controls+1)

    @property
    def n_controls(self) -> int:
        return self.agent.joystick.n_tiles

    def decode_action(self, action: int) -> dict[str, int]:
        r"""Decodes integer action to intepretable variables.

        Returns
        -------
        Additional key to 'push' and 'look':
        'control': int
            Value in {0, ..., n_controls-1} for joystick movement.
        If 'push' is attempted, both 'control' and 'look' are set accordingly.

        """
        action = int(action)
        n = self.n_boxes+1 if self.use_vision else 1

        push = self.n_boxes
        control, look = divmod(action, n)
        if not self.use_vision:
            look = self.n_boxes

        if action==self.n_controls*n: # 'push' action
            control = 0
            if self.agent.pos in self.arena.boxes:
                push = self.arena.boxes.index(self.agent.pos)
            if self.use_vision:
                look = push
        return {
            'push': push, 'control': control, 'look': look,
        }

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        _, reward, *_ = super().step(action)
        reward -= self.agent.move(self.decode_action(action)['control'])
        observation, info = self._get_observation_and_info()
        return observation, reward, False, False, info

    def extract_agt_states(self, block_data):
        agt_states = [{'pos': int(pos)} for pos in discretize_trajectory(
            block_data['t'], block_data['pos_xyz'][:, :2],
            resol=self.arena.resol, radius=block_data['radius'],
        )]
        return agt_states

    def extract_controls(self, block_data: dict) -> Array:
        controls = discretize_trajectory(
            block_data['t'], block_data['joystick'],
            resol=self.agent.joystick_resol, radius=1., edges=False,
        )
        return controls

    def extract_actions(self, block_data: dict) -> Array:
        pushes, looks = self.extract_pushes_and_looks(block_data)
        controls = self.extract_controls(block_data)
        n = self.n_boxes+1 if self.use_vision else 1
        actions = controls*n+(looks if self.self.use_vision else 0)
        actions[pushes<self.n_boxes] = self.n_controls*n
        return actions
