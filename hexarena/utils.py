import os
from pathlib import Path
import h5py
import numpy as np

from . import DATA_DIR
from .alias import Array

MONKEY_SUBJECTS = ['marco', 'dylan', 'viktor']
HUMAN_SUBJECTS = [
    'H01', 'H02', 'H03', 'H04', 'H05', 'H06', 'H07', 'H08',
    'H09', 'H10', 'H11', 'H12', 'H13', 'H14',
]


def get_data_pth(subject: str) -> Path:
    r"""Returns mat file path.

    Args
    ----
    subject:
        Subject name, can be 'marco', 'dylan' or 'viktor'.

    Returns
    -------
    data_pth:
        Path to the mat file.

    """
    if subject in MONKEY_SUBJECTS:
        data_pth = DATA_DIR/'monkeys_arena'/f'data_{subject}.mat'
    elif subject in HUMAN_SUBJECTS:
        data_pth = DATA_DIR/'humans_screen/data_humans_screen.mat'
    else:
        raise ValueError(f"Unrecognized subject '{subject}'")
    assert os.path.exists(data_pth), f"{data_pth} not found"
    return data_pth


def get_valid_blocks(
    subject: str,
    min_duration: float|None = None,
    min_pos_ratio: float = 0.,
    min_gaze_ratio: float = 0.,
    min_push_per_box: int = 2,
    min_reward: int = 5,
) -> dict[tuple[str, int], dict[str, int|float]]:
    r"""Returns information of valid blocks saved in the mat file.

    Args
    ----
    subject:
        Subject name.
    min_duration:
        Mininum duration of a block, in seconds.
    min_pos_ratio:
        Minimum valid data ratio for monkey position data.
    min_gaze_ratio:
        Minimum valid data ratio for monkey gaze data.
    min_push:
        Minimum number of pushes on each box.
    min_reward:
        Minimum counts of collected rewards.

    Returns
    -------
    block_infos:
        A dict with block ID `(session_id, block_idx)` as keys, each value is a
        dict containing summary information of valid blocks, containing keys:
        - 'duration': float, block duration in seconds
        - 'pos_ratio': float, valid data ratio of position data
        - 'gaze_ratio': float, valid data ratio of gaze data
        - 'push': int, number of pushes
        - 'reward': int, number of rewards
        - 'kappa': float, cue reliability
        - 'gamma': float, shape parameter of Gamma distribution

    """
    assert subject in MONKEY_SUBJECTS+HUMAN_SUBJECTS
    if min_duration is None:
        if subject in MONKEY_SUBJECTS:
            min_duration = 300
        if subject in HUMAN_SUBJECTS:
            min_duration = 120
    with h5py.File(get_data_pth(subject), 'r') as f:
        num_sessions = len(f['session']['id'])
        block_infos = {}
        for s_idx in range(num_sessions):
            if subject in HUMAN_SUBJECTS and subject!=''.join([chr(c) for c in f[f['session']['subject'][s_idx, 0]][:, 0]]):
                continue
            session_id = ''.join([chr(c) for c in f[f['session']['id'][s_idx, 0]][:, 0]])
            blocks = f[f['session']['block'][s_idx, 0]]
            num_blocks = len(blocks['continuous'])
            for b_idx in range(num_blocks):
                block = f[blocks['events'][b_idx][0]]
                tic = np.array(block['tStartBeh']).item()
                toc = np.array(block['tEndBeh']).item()
                duration = toc-tic
                if duration<min_duration:
                    continue
                meta = {'duration': np.round(duration*1000).item()/1000} # precision 1 ms

                block = f[blocks['continuous'][b_idx][0]]
                t = np.array(block['t']).squeeze()
                mask = t<=duration
                pos_xyz = np.array(block['position']).squeeze()
                if pos_xyz.shape==(len(t), 3):
                    pos_xyz = pos_xyz[mask]
                    pos_ratio = 1-np.any(np.isnan(pos_xyz[:, :2]), axis=1).mean().item()
                else:
                    pos_ratio = 0.
                meta.update({'pos_ratio': pos_ratio})
                gaze_xyz = np.array(block['eyeArenaInt']).squeeze()
                if gaze_xyz.shape==(len(t), 3):
                    gaze_xyz = gaze_xyz[mask]
                    gaze_ratio = 1-np.any(np.isnan(gaze_xyz[:, :2]), axis=1).mean().item()
                else:
                    gaze_ratio = 0.
                meta.update({'gaze_ratio': gaze_ratio})
                if meta['pos_ratio']<min_pos_ratio or meta['gaze_ratio']<min_gaze_ratio:
                    continue

                block = f[blocks['events'][b_idx][0]]
                pushes = np.array(block['tPush']['id'], dtype=int).squeeze()
                if min([(pushes==i).sum().item() for i in range(1, 4)])<min_push_per_box:
                    continue
                flags = np.array(block['pushLogical']['all'], dtype=bool).squeeze()
                if flags.sum()<min_reward:
                    continue
                meta.update({
                    'push': len(pushes), 'reward': np.sum(flags).item(),
                })

                block = f[blocks['params'][b_idx][0]]
                if 'isExample' in block and np.array(block['isExample']).astype(bool).item():
                    continue
                kappas = np.array(block['kappa']).squeeze()
                if np.any(np.isnan(kappas)) or len(np.unique(kappas))>1:
                    continue
                meta['kappa'] = np.unique(kappas).item()
                taus = np.array(block['schedules']).squeeze()
                if np.any(np.isnan(taus)):
                    continue
                gamma = np.array(block['gammaShape'])[0, 0].item()
                if subject in MONKEY_SUBJECTS and (
                    (gamma==1. and set(taus)!=set([15., 21., 35.]))
                    or
                    (gamma==10. and set(taus)!=set([7., 14., 21.]))
                ):
                    continue
                meta['gamma'] = gamma

                block_infos[(session_id, b_idx)] = meta
    return block_infos


def load_block_data(subject: str, session_id: str, block_idx: int) -> dict:
    r"""Loads one block data from mat file.

    Compatible with data files prepared in May 2024, e.g. 'data_Marco.mat',
    see `dataset_info.rtf` for more details. Only exponential food schedule is
    supported now.

    Args
    ----
    subject:
        Subject name.
    session_id:
        A 8-digit string of experiment session, typically in the format of
        'YYYYMMDD'.
    block_idx:
        Index of experiment block, starting from 0.

    Returns
    -------
    block_data:
        A dictionary containing raw data, time unit is 'sec' and space unit is
        `mm`. It contains keys:
        - `t`: `(n_steps,)`. Time axis of the block.
        - `pos_xyz`: `(n_steps, 3)`. 3D coordinates of the monkey position.
        - `head_xyz`: `(n_steps, 3)`. Unit vectors of head direction.
        - `eye_h`: `(n_steps,)`. Horizontal eye position, in degrees.
        - `eye_v`: `(n_steps,)`. Vertical eye position, in degrees.
        - `gaze_xyz`: `(n_steps, 3)`. 3D coordinates of the monkey gaze.
        - `cues`: `(n_steps, 3)`. Color cue values for three boxes, ordered as
        'northeast' (0), 'northwest' (1), 'south' (2).
        - `joystick`: `(n_steps, 2)`. Joystick control, used in human experiment.
        - `push_t`: `(n_pushes,)`. Time of push events.
        - `push_idx`: `(n_pushes,)`. Box index of each push, in [0, 3).
        - `push_flag`: `(n_pushes,)`. Whether a reward is obtained of each push.
        - `gamma_shape`: The shape parameter of Gamma distribution, `1.` means
        exponential distribution.
        - `kappas`: `(3,)`. Noise level of each box.
        - `taus`: `(3,)`. Expectation of drawn intervals.
        - `intervals`: list of 1D array. The reward intervals at pushes of each
        boxes. In `gamma_shape==10` experiments, the initial reward interval is
        included, while in `gamma_shape==1` experiments, the first interval is
        not saved.

    """
    block_data = {}
    if subject in HUMAN_SUBJECTS:
        block_data['radius'] = 140.
    with h5py.File(get_data_pth(subject), 'r') as f:
        session_ids = []
        num_sessions = len(f['session']['id'])
        for s_idx in range(num_sessions):
            _session_id = ''.join([chr(c) for c in f[f['session']['id'][s_idx, 0]][:, 0]])
            session_ids.append(_session_id)
        if subject in MONKEY_SUBJECTS:
            session_idx = session_ids.index(session_id)
        else:
            subjects = []
            for s_idx in range(num_sessions):
                _subject = ''.join([chr(c) for c in f[f['session']['subject'][s_idx, 0]][:, 0]])
                subjects.append(_subject)
            session_idx = subjects.index(subject)
            assert session_ids[session_idx]==session_id
        blocks = f[f['session']['block'][session_idx, 0]]

        block = f[blocks['events'][block_idx][0]]
        tic = np.array(block['tStartBeh']).item()
        toc = np.array(block['tEndBeh']).item()
        duration = toc-tic
        block_data['push_t'] = np.array(block['tPush']['all'], dtype=float).squeeze()
        block_data['push_idx'] = (np.array(block['tPush']['id'], dtype=int).squeeze()+1)%3
        block_data['push_flag'] = np.array(block['pushLogical']['all'], dtype=bool).squeeze()

        block = f[blocks['continuous'][block_idx][0]]
        block_data['t'] = np.array(block['t']).squeeze()
        mask = block_data['t']<=duration
        block_data['pos_xyz'] = np.array(block['position']).squeeze()
        block_data['head_xyz'] = np.array(block['headDirVec']).squeeze()
        block_data['gaze_xyz'] = np.array(block['eyeArenaInt']).squeeze()
        for key in ['pos_xyz', 'head_xyz', 'gaze_xyz']:
            if block_data[key].shape==(len(block_data['t']), 3):
                block_data[key] = block_data[key][mask]
            else:
                block_data[key] = np.full((mask.sum(), 3), fill_value=np.nan)
            if subject in HUMAN_SUBJECTS:
                block_data[key][:, 1] = -block_data[key][:, 1] # upside down for human data
        block_data['gaze_xyz'][(block_data['gaze_xyz'][:, :2]**2).sum(axis=1)>(block_data['pos_xyz'][:, :2]**2).sum(axis=1).max()] = np.nan
        if 'joystick' in block:
            block_data['joystick'] = np.array(block['joystick'])[mask]
        block_data['t'] = block_data['t'][mask]
        block_data['cues'] = np.stack([
            np.array(block['visualCueSignal'][f'box{i}']).squeeze() for i in [2, 3, 1]
        ], axis=1)[mask]

        block = f[blocks['params'][block_idx][0]]
        block_data['gamma_shape'] = np.array(block['gammaShape']).item()
        kappa2, kappa0, kappa1 = np.array(block['kappa']).squeeze()
        block_data['kappas'] = np.array([kappa0, kappa1, kappa2])
        assert len(np.unique(block_data['kappas']))==1, "Noise level should be the same for all boxes."
        tau2, tau0, tau1 = np.array(block['schedules']).squeeze()
        block_data['taus'] = np.array([tau0, tau1, tau2])
        if 'rewardWaitTime' in block:
            intervals2 = np.array(block['rewardWaitTime']['box1']).reshape(-1)
            intervals0 = np.array(block['rewardWaitTime']['box2']).reshape(-1)
            intervals1 = np.array(block['rewardWaitTime']['box3']).reshape(-1)
            if 'rewardWaitTimeInitial' in block:
                t2, t0, t1 = np.array(block['rewardWaitTimeInitial']).squeeze()
                intervals2 = np.array([t2, *intervals2])
                intervals0 = np.array([t0, *intervals0])
                intervals1 = np.array([t1, *intervals1])
            block_data['intervals'] = [intervals0, intervals1, intervals2]
    return block_data


def align_block_data(block_data: dict) -> None:
    r"""Rotates and flips data in space to have a fixed box order.

    Args
    ----
    block_data:
        Data directly read from mat file using `load_block_data`. All
        information regarding spatial coordinates and box identity will be
        properly transformed so that box 0 is the worst box (e.g. tau=35) and
        box 2 is the best (e.g. tau=15).

    """
    def rot_xy(xy, theta):
        t = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
        xy = np.matmul(xy, t)
        return xy
    if 'joystick' in block_data:
        raise NotImplementedError
    tau_2, tau_1, tau_0 = np.sort(block_data['taus'])
    keys = ['pos_xyz', 'head_xyz', 'gaze_xyz']
    if tuple(block_data['taus'])==(tau_0, tau_1, tau_2):
        # no change
        new_order = [0, 1, 2]
    if tuple(block_data['taus'])==(tau_0, tau_2, tau_1):
        # flip along 30 deg axis, box 0->0, 1->2, 2->1
        for key in keys:
            xy = block_data[key][:, :2]
            xy = rot_xy(xy, np.pi/3)
            xy[:, 0] = -xy[:, 0]
            xy = rot_xy(xy, -np.pi/3)
            block_data[key][:, :2] = xy
        new_order = [0, 2, 1]
    if tuple(block_data['taus'])==(tau_1, tau_0, tau_2):
        # flip along y axis, box 0->1, 1->0, 2->2
        for key in keys:
            xy = block_data[key][:, :2]
            xy[:, 0] = -xy[:, 0]
            block_data[key][:, :2] = xy
        new_order = [1, 0, 2]
    if tuple(block_data['taus'])==(tau_1, tau_2, tau_0):
        # rotate 120 deg, box 0->1, 1->2, 2->0
        for key in keys:
            xy = block_data[key][:, :2]
            xy = rot_xy(xy, 2*np.pi/3)
            block_data[key][:, :2] = xy
        new_order = [2, 0, 1]
    if tuple(block_data['taus'])==(tau_2, tau_0, tau_1):
        # to rotate -120 deg, box 0->2, 1->0, 2->1
        for key in keys:
            xy = block_data[key][:, :2]
            xy = rot_xy(xy, -2*np.pi/3)
            block_data[key][:, :2] = xy
        new_order = [1, 2, 0]
    if tuple(block_data['taus'])==(tau_2, tau_1, tau_0):
        # flip along -30 deg axis, box 0->2, 1->1, 2->0
        for key in keys:
            xy = block_data[key][:, :2]
            xy = rot_xy(xy, -np.pi/3)
            xy[:, 0] = -xy[:, 0]
            xy = rot_xy(xy, np.pi/3)
            block_data[key][:, :2] = xy
        new_order = [2, 1, 0]
    push_idx = block_data['push_idx'].copy()
    for i in range(3):
        push_idx[block_data['push_idx']==new_order[i]] = i
    block_data['push_idx'] = push_idx
    block_data['cues'] = block_data['cues'][:, new_order]
    block_data['taus'] = block_data['taus'][new_order]
    if 'intervals' in block_data:
        block_data['intervals'] = [block_data['intervals'][i] for i in new_order]


def get_food_avails(
    push_t: Array, intervals: Array, num_steps: int, dt: float = 1.,
    tau: float|None = None, first_rewarded: bool|None = None,
) -> Array:
    r"""Returns food availability trace.

    Args
    ----
    push_t: float, `(num_pushes,)`.
        Push time at a single box, in seconds.
    intervals: float, `(num_pushes,)` or `(num_pushes+1,)`.
        Drawn intervals after each push. For Gamma distribution of shape 10, the
        drawn interval at the beginning of the block (before first push) is also
        provided. For exponential schedule (`gamma_shape==1`), it needs to be
        guessed based on the outcome of first push.
    num_steps:
        Number of time steps.
    dt:
        Time step size, in seconds.
    tau:
        The expectation of reward intervals for exponential distribution, used
        for guessing the first drawn interval.
    first_rewarded:
        Whether the first push is rewarded, used for guessing the first drawn
        interval.

    Returns
    -------
    foods: bool, `(num_steps,)`
        Food availability at each time step.

    """
    n_pushes = len(push_t)
    if len(intervals)==n_pushes:
        assert not (tau is None or first_rewarded is None), (
            "'tau' and 'first_rewarded' needs to be provided to guess the first"
            "drawn interval"
        )
        rng = np.random.default_rng(0)
        while True:
            t = rng.gamma(1, tau)
            if first_rewarded==(t<push_t[0]):
                break
        intervals = np.array([t, *intervals])
    foods = np.full((num_steps+1,), fill_value=True)
    foods[:int(np.ceil(intervals[0]/dt))] = False
    for i in range(n_pushes):
        tic = int(np.ceil(push_t[i]/dt))
        toc = int(np.ceil((push_t[i]+intervals[i+1])/dt))
        foods[tic:toc] = False
    return foods
