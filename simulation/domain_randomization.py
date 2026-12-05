"""Simulation-only domain randomization and temporally coherent RGB perturbations.
The external Taxim scene must supply calibrated IDs, textures and baseline parameters.
No hardware commands, no fabricated contact labels.
"""
from dataclasses import dataclass,asdict
import numpy as np


@dataclass(frozen=True)
class TrialRandomization:
    lateral_friction: float
    force_multiplier: float
    brightness: float
    contrast: float
    rgb_gain: tuple
    noise_std: float
    texture_index: int
    light_direction: tuple


def sample(seed,texture_count):
    if texture_count<1: raise ValueError('Provide explicit texture inventory')
    rng=np.random.default_rng(seed)
    return TrialRandomization(float(rng.uniform(.2,.8)),float(rng.uniform(.95,1.05)),float(rng.uniform(.85,1.15)),float(rng.uniform(.85,1.15)),tuple(rng.uniform(.9,1.1,3).tolist()),float(rng.uniform(0,.015)),int(rng.integers(texture_count)),tuple(rng.uniform([-.5,-.5,.8],[.5,.5,1.2]).tolist()))


def apply_pybullet(client,trial,contacts,textured_links,texture_ids):
    """Apply before simulated execution. client is an existing PyBullet client.
    contacts/textured_links: iterable of (bodyUniqueId, linkIndex); use actual scene IDs.
    Effective contact friction may combine both bodies' coefficients in the engine.
    """
    if not contacts or not textured_links: raise ValueError('Require actual scene bindings')
    texture=texture_ids[trial.texture_index]
    for body,link in contacts: client.changeDynamics(body,link,lateralFriction=trial.lateral_friction)
    for body,link in textured_links: client.changeVisualShape(body,link,textureUniqueId=texture)
    # Use this multiplier only in the simulator's existing force/torque command;
    # do not relabel an existing recorded trial after modifying physics.
    return {'force_multiplier':trial.force_multiplier,'lightDirection':list(trial.light_direction),'randomization':asdict(trial)}


def augment_rgb(video,trial,seed):
    """RGB appearance-only operation on [T,H,W,3] uint8; shared style per clip.
    The noise is independent per pixel/frame. Does not perturb tactile data or labels.
    """
    a=np.asarray(video)
    if a.ndim!=4 or a.shape[-1]!=3 or a.dtype!=np.uint8: raise ValueError('Expected RGB uint8 video')
    rng=np.random.default_rng(seed); x=a.astype(np.float32)/255
    x=((x-.5)*trial.contrast+.5)*trial.brightness*np.asarray(trial.rgb_gain,dtype=np.float32)
    x=x+rng.normal(0,trial.noise_std,x.shape)
    return np.rint(np.clip(x,0,1)*255).astype(np.uint8)
