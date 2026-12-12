import yaml
from itertools import product, combinations
from jarvis.config import from_cli
from irc import rational
from irc.utils.env import TimeLimit

from .. import STORE_DIR
from ..env import BanditForagingEnv, ArenaForagingEnv


def main(
    arena_resol: int|None = 4,
    joystick_resol: int = 2,
    dt: float = 0.5,
    use_vision: bool = True,
    time_limit: float = 180.,
    spec_pth: str = 'rational.spec.yaml',
    min_epoch: int = 200,
    n_policies: int|None = None,
):
    r"""Trains rational policies.

    Args
    ----
    arena_resol:
        Resolution of the arena, needs to be an even number. If ``None``, the
        bandit version of the environment will be used.
    joystick_resol:
        Resolution of joystick control, only valid when `arena_resol` is not
        ``None``.
    dt:
        Time step size in seconds.
    use_vision:
        Whether vision is used in observation.
    time_limit:
        Time limit of each episode, in seconds.
    spec_pth:
        Path to the yaml file that specifies the parameter grid.
    min_epoch:
        Mininum number of training epochs.
    n_policies:
        Number of rational policies to be trained in total.

    """
    taus = [2, 4, 8] # place-holder
    if arena_resol is None:
        env = BanditForagingEnv(taus, dt=dt, use_vision=use_vision)
        cache_dir = STORE_DIR/'bandit.env_[dt{:.g}][{}]'.format(dt, 'V' if use_vision else 'B')
    else:
        control_model_pth = STORE_DIR/f'movement.control_[arena{arena_resol}][joystick{joystick_resol}][dt{dt}].pkl'
        assert control_model_pth.exists(), f"Movement control model unavailable ({control_model_pth})"
        env = ArenaForagingEnv(
            taus, dt=dt, use_vision=use_vision, agent={
                'arena_resol': arena_resol, 'joystick_resol': joystick_resol,
                'move_probs': control_model_pth,
            },
        )
        cache_dir = STORE_DIR/f'arena.env_[arena{arena_resol}][joystick{joystick_resol}][dt{dt}]'

    with open(STORE_DIR/spec_pth, 'r') as f:
        spec = yaml.safe_load(f)
    params = []
    for taus, alpha, kappa, move_price in product(
        combinations(spec['taus'], 3), spec['alpha'], spec['kappa'], spec['move_price']
    ):
        env.taus = taus
        for box in env.boxes:
            box.alpha = alpha
            box.kappa = kappa
        env.agent.move_price = move_price
        params.append(env.get_param())
    rational(
        TimeLimit(env, int(time_limit/dt)), params,
        belief_mode='none', seeds=spec['seed'],
        gammas=spec['gamma'], ent_coefs=spec['ent_coef'],
        min_epoch=min_epoch, n_policies=n_policies,
        cache_dir=cache_dir, show_summary=True,
    )


if __name__=='__main__':
    main(**from_cli())
