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
from .utils import get_food_avails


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
        return np.array([*self.taus, *self.agent.get_param()])

    def set_param(self, param) -> None:
        self.taus = np.array(param[:3])
        self.agent.set_param(param[3:])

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

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        raise NotImplementedError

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

    def extract_vision(self, block_data: dict):
        raise NotImplementedError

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
            # {0, ..., n_boxes-1} for 'push', {n_boxes, ..., 2*n_boxes} for 'look'
            self.action_space = Discrete(2*self.n_boxes+1)
        else:
            # {0, ..., n_boxes-1} for 'push', n_boxes for 'wait'
            self.action_space = Discrete(self.n_boxes+1)

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        push = action<self.n_boxes
        reward = self.agent.interact(push)
        self.rewarded = False
        for i in range(self.n_boxes):
            _reward = self.boxes[i].step(action==i)
            reward += _reward
            self.rewarded |= _reward>0
        if self.use_vision:
            if action==2*self.n_boxes:
                self.seen = (0., 0.)
            else:
                self.seen = self.agent.look(self.boxes[action%self.n_boxes].colors)
        observation, info = self._get_observation_and_info()
        return observation, reward, False, False, info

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

    agent: ArenaAgent

    def __init__(self,
        arena: Arena|dict|None = None,
        agent: ArenaAgent|dict|None = None,
        vel_max: float = 1.0,
        **kwargs,
    ):
        if isinstance(arena, Arena):
            self.arena = arena
        else:
            arena = Config(arena).fill({'_target_': 'hexarena.arena.Arena'})
            self.arena: Arena = arena.instantiate()

        if isinstance(agent, dict) or agent is None:
            agent = Config(agent).fill({'_target_': 'hexarena.agent.ArenaAgent'})
        agent.arena = self.arena
        super().__init__(agent=agent, **kwargs)
        self.agent.vel_max = vel_max*self.dt
        assert self.arena.n_boxes==self.n_boxes
        for i in range(self.n_boxes):
            self.boxes[i].pos = self.arena.boxes[i]
        self.action_space = self.agent.action_space

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        push, move = self.agent.decode_action(action)
        reward = self.agent.interact(push, move)
        rewarded = False
        for box in self.boxes:
            _reward = box.step(push and move==box.pos)
            reward += _reward
            rewarded |= _reward>0
        observation, info = self._get_observation_and_info(rewarded)
        return observation, reward, False, False, info

    def convert_experiment_data(self, block_data: dict, arena_radius=1860.) -> dict:
        r"""Converts raw experiment data to sequences at discrete time steps.

        Spatial discretization is done to `pos` and `gaze`.

        Args
        ----
        block_data:
            One block of raw data, see `BaseForagingEnv.convert_experiment_data`
            for more details.
        arena_radius:
            Radius of the arena, in mm.

        Returns
        -------
        env_data:
            A dictionary containing sequential data, with keys additional to
            what `BaseForagingEnv` returned:
            - `pos`: int, `(n_steps+1,)`. Monkey position in `[-1, n_tiles)`,
            with '-1' for missing data.
            - `gaze`: int, `(n_steps+1,)`. Gaze position in `[-1, n_tiles)`,
            with '-1' for missing data.

        """
        env_data = super().convert_experiment_data(block_data)
        n_steps = len(env_data['push'])
        t = block_data['t']

        def get_trajectory(xyz: Array) -> Array:
            r"""Extracts 2D trajectories as in tile indices.

            Args
            ----
            xyz: float, `(n_stamps, 3)`
                Raw 3D coordinates in mm with time stamps marked in `t`.

            Returns
            -------
            vals: int, `(n_steps,)`
                Tile indices at each time step of size `self.dt`. '-1' for
                missing data.

            """
            xy = xyz[:, :2]/arena_radius
            vals = []
            for i in range(n_steps+1):
                _xy = xy[(t>=(i-0.5)*self.dt)&(t<(i+0.5)*self.dt), :]
                if np.all(np.isnan(_xy[:, 0])) or np.all(np.isnan(_xy[:, 1])):
                    vals.append(-1) # data gap
                else:
                    _xy = np.nanmean(_xy, axis=0)
                    vals.append(self.arena.nearest_tile(_xy))
            vals = np.array(vals, dtype=int)
            return vals
        pos = get_trajectory(block_data['pos_xyz'])
        gaze = get_trajectory(block_data['gaze_xyz'])

        # when a box is pushed, monkey location is forced to be at the tile
        for i in range(n_steps):
            if pos[i+1]>=0 and env_data['push'][i]>=0: # missing data will not be filled
                pos[i+1] = self.arena.boxes[env_data['push'][i]]

        env_data.update({'pos': pos, 'gaze': gaze})
        return env_data

    def convert_simulated_data(self,
        infos: list[dict],
        actions: Sequence[int],
    ) -> dict:
        r"""Converts an episode ran by the environment.

        Args
        ----
        infos:
            `info` returned by `reset` and `step` in one episode.

        Returns
        -------
        env_data:
            Converted data with the same format as returned by
            `convert_experiment_data`.

        """
        pos, gaze, rewarded, colors, foods = [], [], [], [], []
        for info in infos:
            pos.append(info['agt_state']['pos'])
            gaze.append(info['agt_state']['gaze'])
            rewarded.append(info['obs']['rewarded'])
            colors.append(info['colors'])
            self.set_env_state(info['env_state'])
            foods.append([
                self.boxes[i].food for i in range(self.n_boxes)
            ])
        pos = np.array(pos).astype(int)
        gaze = np.array(gaze).astype(int)
        rewarded = np.array(rewarded).astype(bool)
        colors = np.stack(colors).astype(float)
        foods = np.stack(foods).astype(bool)
        push = []
        for action in actions:
            _push, _move, _ = self.monkey.decode_action(action)
            if _push:
                push.append(self.arena.boxes.index(_move))
            else:
                push.append(-1)
        push = np.array(push).astype(int)
        env_data = {
            'pos': pos, 'gaze': gaze, 'colors': colors,
            'push': push, 'rewarded': rewarded, 'foods': foods,
        }
        return env_data

    def _count_pushes(self,
        push: Array, rewarded: Array,
    ) -> Array:
        r"""Counts successful and total pushes for all boxes.

        Args
        ----
        push: int, `(num_steps,)`
            Index of the box pushed, see `convert_experiment_data` for more
            details.
        rewarded: bool, `(num_steps+1,)`
            Whether the monkey is rewarded or not, see `convert_experiment_data`
            for more details.

        Returns
        -------
        counts: int, `(num_steps+1, num_boxes, 2)`
            `counts[..., 0]` is the counts of successful pushes for each box.
            `counts[..., 1]` is the counts of total pushes for each box.

        """
        num_steps = len(push)
        counts = np.zeros((num_steps+1, self.n_boxes, 2), dtype=int)
        for t in range(num_steps):
            counts[t+1] = counts[t]
            if rewarded[t+1]: # successful count
                counts[t+1, push[t], 0] += 1
            if push[t]>=0: # total count
                counts[t+1, push[t], 1] += 1
        return counts

    def _extract_agt_states(self, env_data: dict) -> list[dict]:
        r"""Extracts monkey states."""
        def fill_nans(x):
            i = np.nonzero(~np.isnan(x))[0][0]
            if i>0:
                x[:i] = x[i]
            for i in range(1, len(x)):
                if np.isnan(x[i]):
                    x[i] = x[i-1]

        push = env_data['push']
        idxs, = (push>=0).nonzero()
        n_steps = len(push)

        pos = env_data['pos'].copy().astype(float); pos[pos<0] = np.nan; fill_nans(pos)
        pos[idxs+1] = np.array(self.arena.boxes)[env_data['push'][idxs]]

        gaze = env_data['gaze'].copy().astype(float); gaze[gaze<0] = np.nan; fill_nans(gaze)
        theta = np.array([
            self.monkey._direction(int(gaze[i]), int(pos[i])) for i in range(n_steps+1)
        ]).astype(float)
        facing = np.round(np.mod(theta/(np.pi/6)+0.5, 12)-0.5)
        facing[idxs+1] = 4*push[idxs]+1
        fill_nans(facing)

        agt_states = [{
            'pos': int(pos[i]), 'facing': int(facing[i]),
        } for i in range(n_steps+1)]
        return agt_states

    def _extract_obss(self, env_data: dict):
        obss = super()._extract_obss(env_data)
        if self.use_vision:
            ... # TODO
            # n_steps = len(env_data['push'])
            # self.reset(seed=0) # remove stochasticity of monkey 'look' method
            # for t in range(n_steps+1):
            #     b_idx = next((i for i, box in enumerate(self.boxes) if env_data['gaze'][t]==box.pos), None)
            #     obss[t].update({
            #         'color': np.array(
            #             (0., 0.) if b_idx is None else self.monkey.look(env_data['colors'][t, b_idx])
            #         ),
            #     })
        return obss

    def extract_episode(self, env_data: dict) -> tuple[list, list, list, Array]:
        agt_states = self._extract_agt_states(env_data)
        env_states = self._extract_env_states(env_data)
        obss = self._extract_obss(env_data)

        n_steps = len(env_data['push'])
        actions = []
        for t in range(n_steps):
            actions.append(self.monkey.encode_action(
                env_data['push'][t]>=0, agt_states[t+1]['pos'],
            ))
        actions = np.array(actions).astype(int)
        return agt_states, env_states, obss, actions

    def plot_arena(self,
        ax: Axes, pos: int, gaze: int, rewarded: bool|None,
        foods: Array|None, colors: Array|None, counts: Array|None,
        artists: list[Artist]|None = None,
    ) -> list[Artist]:
        r"""Plots experimenter view of one step.

        Monkey position, monkey gaze, food status and color cues will be plotted
        for one step.

        Args
        ----
        ax:
            Axis to plot figure.
        pos, gaze:
            Tile index for monkey position and gaze.
        rewarded:
            Whether the monkey was rewarded from last action. The position tile
            will be colored red if ``True``, blue if ``False``, and yellow if
            ``None``.
        foods: bool, `(num_boxes,)`
            Food status in each box. If provided, red (``True``) or blue
            (``False``) bars will be plotted.
        colors: (num_boxes, height, width)
            Float array of color cues of each box, in [0, 1).
        counts: (num_boxes, 2)
            Push counts since the beginning of the episode. Two numbers in each
            row are counts of successful pushes and total pushes.
        artists:
            Artist of objects to render. If provided, properties of each artist
            will be updated accordingly.

        Returns
        -------
        artists:
            A list of artists, including:
            - A patch for monkey position,
            - A marker for monkey gaze,
            - Bars for food status.
            - Images for color cues.
            - Texts for push counts.

        """
        if rewarded is None:
            tile_color = 'yellow'
        else:
            tile_color = 'red' if rewarded else 'blue'
        if foods is None or colors is None:
            foods_color = ['none']*self.n_boxes
        else:
            foods_color = ['red' if food else 'blue' for food in foods]
        if colors is None:
            colors = np.full((self.n_boxes, 1, 1), np.nan)
        if counts is None:
            texts = ['']*self.n_boxes
        else:
            texts = ['{}/{}'.format(*count) for count in counts]
        if artists is None:
            h_pos = self.arena.plot_tile(ax, pos, tile_color)
            h_pos.set_alpha(0.4)
            h_gaze = ax.scatter(
                *(self.arena.anchors[gaze] if gaze>=0 else (np.nan, np.nan)),
                s=200/self.arena.resol, marker='o', edgecolor='none', facecolor='green',
            )
            h_foods, h_boxes, h_counts = [], [], []
            for i, box in enumerate(self.boxes):
                x, y = np.array(self.arena.anchors[box.pos])*1.5
                *_, h, w = colors.shape
                s = 0.2 # dimension for color cue
                dx, dy = min(w/h, 1)*s, min(1, h/w)*s
                h_food, = ax.plot(
                    [x-dx, x+dx], [y+1.2*dy, y+1.2*dy],
                    color=foods_color[i], linewidth=2, zorder=2,
                )
                h_foods.append(h_food)
                h_box = ax.imshow(
                    colors[i], extent=[x-dx, x+dx, y-dy, y+dy], zorder=2,
                    vmin=0, vmax=1, cmap=get_cmap(), interpolation='nearest',
                )
                h_boxes.append(h_box)
                h_count = ax.text(
                    x, y+np.sign(y)*1.8*s, texts[i], ha='center', va='center',
                )
                h_counts.append(h_count)
        else:
            h_pos, h_gaze = artists[:2]
            h_foods = artists[2:(2+self.n_boxes)]
            h_boxes = artists[(2+self.n_boxes):(2+2*self.n_boxes)]
            h_counts = artists[(2+2*self.n_boxes):(2+3*self.n_boxes)]
            self.arena.plot_tile(ax, pos, tile_color, h_tile=h_pos)
            h_gaze.set_offsets(self.arena.anchors[gaze] if gaze>=0 else (np.nan, np.nan))
            for i in range(self.n_boxes):
                h_foods[i].set_color(foods_color[i])
                h_boxes[i].set_data(colors[i])
                h_counts[i].set_text(texts[i])
        artists = [h_pos, h_gaze]+h_foods+h_boxes+h_counts
        return artists

    def play_episode(self,
        pos: Array, gaze: Array|None = None,
        colors: Array|None = None,
        push: Array|None = None,
        rewarded: Array|None = None,
        foods: Array|None = None,
        beliefs: Array|None = None,
        tmin: int|None = None, tmax: int|None = None,
        figsize: tuple[float, float]|None = None,
        use_sec: bool = True,
        **kwargs,
    ) -> tuple[Figure, FuncAnimation]:
        r"""Creates animation of one episode.

        See more details in `plot_arena` and `plot_beliefs`.

        Args
        ----
        pos, gaze, colors, push, rewarded, foods:
            Episode data formatted by the environment, see
            `convert_experiment_data` for more details.
        beliefs:
            Beliefs about the environment.
        tmin, tmax:
            Time index range to visualize.
        figsize:
            Figure size.
        use_sec:
            Whether to use seconds as time units. If ``False``, will use time
            steps as units.

        Returns
        -------
        fig, ani:
            Object of the figure and animation.

        """
        n_steps = len(pos)-1
        if gaze is None:
            gaze = np.full((n_steps+1,), fill_value=-1, dtype=int)
        else:
            assert gaze.shape==(n_steps+1,)
        if colors is None:
            colors = [None]*(n_steps+1)
        else:
            assert colors.shape[:2]==(n_steps+1, self.n_boxes)
        if push is None or rewarded is None:
            rewarded = [None]*(n_steps+1)
            counts = [None]*(n_steps+1)
        else:
            assert push.shape==(n_steps,) and rewarded.shape==(n_steps+1,)
            rewarded = [None]+[rewarded[t+1] if push[t]>=0 else None for t in range(n_steps)]
            counts = self._count_pushes(push, rewarded)
        if foods is None:
            foods = [None]*(n_steps+1)
        else:
            assert foods.shape==(n_steps+1, self.n_boxes)
        if beliefs is not None:
            raise NotImplementedError("Visualization of beliefs not implemented.")

        tmin = 0 if tmin is None else tmin
        tmax = n_steps+1 if tmax is None else min(tmax, n_steps+1)
        if figsize is None:
            figsize = (4.5, 4) if beliefs is None else (7.5, 4)
        fig = plt.figure(figsize=figsize)

        if beliefs is None:
            ax = fig.add_axes([0.1, 0.05, 0.8, 0.9])
        else:
            ax = fig.add_axes([0.05, 0.05, 0.45, 0.9])
        self.arena.plot_mesh(ax)
        ax.set_xlim([-1.5, 1.5])
        ax.set_ylim([-1.6, 1.2])
        artists_a = self.plot_arena(
            ax, pos[tmin], gaze[tmin], rewarded[tmin], foods[tmin], colors[tmin], counts[tmin],
        )
        h_title = ax.set_title('')

        if beliefs is None:
            artists_b = []
        else:
            n = self.n_boxes
            gap = 0.05
            h = (0.8-(n-1)*gap)/n
            axes = []
            for i in range(n):
                axes.append(fig.add_axes([0.6, 0.1+(n-i-1)*(h+gap), 0.35, h]))
            artists_b = self.plot_beliefs(
                axes, p_boxes[tmin], p_max=p_boxes[tmin:tmax].max(),
            )

        def update(t, artists_a, artists_b):
            artists_a = self.plot_arena(
                ax, pos[t], gaze[t], rewarded[t],
                foods[t], colors[t], counts[t], artists_a,
            )
            if beliefs is not None:
                raise NotImplementedError
                artists_b = self.plot_beliefs(
                    axes, p_boxes[t], artists=artists_b,
                )
            h_title.set_text(r'$t$='+'{}'.format(
                '{:d} sec'.format(int(np.floor(t*self.dt))) if use_sec else t
            ))
            return *artists_a, *artists_b, h_title
        ani = FuncAnimation(
            fig, update, fargs=(artists_a, artists_b), frames=range(tmin, tmax), blit=True,
        )
        return fig, ani
