"""Offline four-corner PEEC bank; only one winding and tap per side can be active."""
import json

import numpy as np

from geometry.corner_bank import make_bank, START
from geometry.pixel_design import ROOT
from simulation.multi_bv_pngf import MultiBVNetwork
from simulation.four_corner_trial import FREQ, OUT
from simulation.hybrid_pngf import filename, reduce_frequency, Table, response

CACHE = ROOT/'output/corner_bank_41x40_v1'


def assemble(bank, folder=CACHE):
    folder.mkdir(parents=True,exist_ok=True)
    meta = folder/'terms.json'
    if meta.exists():
        if json.loads(meta.read_text())['identity']!=bank.identity:
            raise ValueError('Incompatible four-corner cache')
        return
    print('Assembling',len(bank.layout.ends),'branches',flush=True)
    net = MultiBVNetwork(bank.layout,bank.g,bank.settings,workers=5)
    for key,value in zip(('e','l','r','cross','via_e','via_l'),(*net.base,net.cross,net.via_e,net.via_l)):
        np.save(folder/f'{key}.npy',value)
    meta.write_text(json.dumps(dict(identity=bank.identity,branches=len(bank.layout.ends)),indent=2))
    print('Terms ready',flush=True)


def partition(bank):
    fixed_panels = bank.layout.owners<0
    for ids,_ in bank.choices:
        fixed_panels[ids] = False
    fixed = np.r_[True,True,fixed_panels[bank.layout.ends].all(1),np.ones(6,bool)]
    return np.flatnonzero(fixed), np.flatnonzero(~fixed)


def ids_for(bank, variable, mask, state):
    active = bank.active(mask,state)
    ids = np.flatnonzero(active[bank.layout.ends[variable-2]].all(1))
    if state[9]>2:
        from simulation.corner_split import mapping
        count = mapping(bank)[1][state[9]]
        ids = np.r_[ids,len(variable)+np.arange(count)]
    return ids


def prepare(bank, freqs, gpu=False, folder=CACHE):
    import time
    from simulation.hybrid_trial_41x40 import cuda_backend
    xp, handles = cuda_backend() if gpu else (np,[])
    assemble(bank,folder)
    fixed,variable = partition(bank)
    print('Fixed/variable',len(fixed),len(variable),flush=True)
    for f in freqs:
        hz = round(f*1e9)
        if (folder/filename(hz)).exists():
            continue
        start = time.monotonic()
        reduce_frequency(folder,hz,xp,bank.g,bank.settings,fixed,variable,assume_a='gen')
        if gpu:
            xp.get_default_memory_pool().free_all_blocks()
        print(f,'GHz',round(time.monotonic()-start,2),'s',flush=True)


SEED = ROOT/'optimization_results_41x40_LC4'/'四角_6BV'/'initial.npz'


def baseline(bank,folder=CACHE,wait=False):
    import time
    with np.load(OUT/'samples.npz') as a:
        np.testing.assert_array_equal(a['body_mask'],bank.initial)
        samples = dict(zip(a['frequencies_ghz'],a['scattering']))
    ids = ids_for(bank,partition(bank)[1],bank.initial,START)
    errors = {}
    while len(errors)<len(FREQ):
        for f in FREQ:
            path = folder/filename(f*1e9)
            if f in errors or (wait and not path.exists()):
                continue
            val = response(Table(path),ids)
            err = float(np.max(abs(val-samples[f])))
            if not 0<=err<2e-6:
                raise ValueError(f'{f} GHz baseline mismatch {err}')
            errors[f] = err
            print(f,err,flush=True)
        if len(errors)<len(FREQ):
            time.sleep(5)
    return errors,samples


def direct(bank,folder,mask,state,frequencies):
    """Solve the selected six-via system without any fixed-block elimination."""
    from scipy.linalg import solve
    from simulation.bv_peec import via_impedance
    from geometry.backside_via import Stadium
    from simulation.panel_integrals import conductor_impedance
    bank.check(mask,state)
    nodes = bank.active(mask,state)
    ids = np.r_[0,1,2+np.flatnonzero(nodes[bank.layout.ends].all(1))]
    n = len(ids)
    e,l,r,c,ve,vl = (np.load(folder/f'{k}.npy',mmap_mode='r')
                      for k in ('e','l','r','cross','via_e','via_l'))
    metal = bank.g['metal_layer']
    ref = bank.g['feed']['reference_impedance_ohm']
    s = bank.settings
    rhs = np.zeros((n+6,2),complex)
    rhs[:2] = 2*np.sqrt(ref)*np.eye(2)
    for f in frequencies:
        hz = f*1e9
        jw = 2j*np.pi*hz
        z = np.empty((n+6,n+6),complex,order='F')
        for i in range(0,n,192):
            cols = ids[i:i+192]
            part = z[:n,i:i+len(cols)]
            part[:] = e[np.ix_(ids,cols)]/jw
            k = 2 if i==0 else 0
            part[2:,k:] += jw*l[np.ix_(ids[2:]-2,cols[k:]-2)]
        z[:n,n:] = c[ids]/jw
        z[n:,:n] = z[:n,n:].T
        z[np.arange(n),np.arange(n)] += conductor_impedance(
            r[ids],hz,metal['conductivity'],metal['thickness']*1e-3)
        via = via_impedance(Stadium(**s['via_dimensions']),bank.g['substrate']['thickness']*1e-3,
                            s['conductivity_S_m'],hz)
        z[n:,n:] = ve/jw+jw*vl+np.eye(6)*via
        answer = solve(z,rhs,assume_a='sym',check_finite=False)
        residual = float(np.max(abs(z@answer-rhs))/(2*np.sqrt(ref)))
        if not residual < 1e-6:
            raise ValueError(f'Bad direct solve residual {residual}')
        yield f,np.eye(2)-np.sqrt(ref)*answer[:2],residual
        del z


def validate(bank,folder=CACHE,wait=False):
    from dataclasses import asdict
    from geometry.corner_bank import model_settings
    from simulation.branch_trial_41x40 import TARGET
    errors,samples = baseline(bank,folder,wait)
    state = (3,1,1,2, 2,2,2,1, 1,2)
    mask = bank.initial.copy()
    mask[8,1] = True
    ids = ids_for(bank,partition(bank)[1],mask,state)
    checks = {}
    for f,reference,residual in direct(bank,folder,mask,state,(4,8.4,16.5)):
        delta = float(np.max(abs(response(Table(folder/filename(f*1e9)),ids)-reference)))
        print(f,'variant',delta,residual,flush=True)
        if not 0<=delta<2e-6:
            raise ValueError(f'Variant mismatch at {f} GHz')
        checks[f] = dict(max_abs_delta=delta,residual=residual)
    record = dict(identity=bank.identity,baseline=errors,checks=checks,variant=state,
                  table_bytes=(len(partition(bank)[1])+2)**2*16+128)
    (folder/'verification.json').write_text(json.dumps(record,indent=2))
    settings = model_settings(bank,START)
    summary = dict(geometry=bank.g,model_settings=settings,target=asdict(TARGET),
                   source='PEEC / Schur + direct checks',reference=str(OUT))
    SEED.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(SEED,mask=bank.initial,frequencies_ghz=FREQ,scattering=[samples[f] for f in FREQ],
                        summary=json.dumps(summary),requires_model_features=np.array(settings['features']))
    return SEED


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',action='store_true')
    args = parser.parse_args()
    bank = make_bank()
    prepare(bank,FREQ,args.gpu)
    print(validate(bank))

