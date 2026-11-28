"""Deterministic DBS over supplied PNGF data; no electromagnetic model implied."""
import numpy as np
from optimization.pngf_core import system_matrix, update_inverse


def optimize(G, incident, output_green, output_incident, initial_mask, groups, objective, seed=42, max_evaluations=1000):
    """Flip groups of degrees of freedom without replacement until a sweep fails.

    objective receives a complex observation matrix, not necessarily S-parameters.
    Groups must not overlap. Shared Yee edges require a physical pixel-to-edge
    mapping, which is not implemented here.
    """
    mask=np.array(initial_mask, dtype=int, copy=True)
    C=system_matrix(G,mask)
    groups=[np.asarray(group,dtype=int) for group in groups]
    if not groups or any(g.ndim!=1 or not len(g) or len(set(g))!=len(g) or np.any(g<0) or np.any(g>=len(mask)) for g in groups):
        raise ValueError('Groups must contain distinct valid indices')
    flat=np.concatenate(groups)
    if len(set(flat)) != len(flat):
        raise ValueError('Overlapping groups require physical pixel-to-edge mapping')
    if max_evaluations < 1: raise ValueError('max_evaluations must be positive')
    inv=np.linalg.inv(C); rng=np.random.default_rng(seed)
    def output(inverse, state): return output_incident-output_green@(inverse@(state[:,None]*incident))
    value=float(objective(output(inv,mask)))
    if not np.isfinite(value): raise ValueError('Initial objective must be finite')
    history=[]; evaluations=0; converged=False
    while evaluations < max_evaluations:
        improved=False
        for group_index in rng.permutation(len(groups)):
            candidate=mask.copy(); candidate[groups[group_index]] ^= 1
            try:
                trial_inv=update_inverse(G,mask,candidate,inv)
                trial=float(objective(output(trial_inv,candidate)))
                if not np.isfinite(trial): raise ValueError('Non-finite candidate objective')
            except np.linalg.LinAlgError as e:
                raise np.linalg.LinAlgError(f'Singular update for group {group_index}') from e
            evaluations+=1; accepted=trial < value
            if accepted: mask,inv,value=candidate,trial_inv,trial; improved=True
            history.append({'evaluation':evaluations,'group':int(group_index),'trial':trial,'best':value,'accepted':bool(accepted)})
            if accepted or evaluations >= max_evaluations: break
        if not improved and evaluations < max_evaluations:
            converged=True; break
    return {'mask':mask,'objective':value,'history':history,'converged':converged,'evaluations':evaluations}
