"""Extend the existing 6-BV tables with independently selectable upper-right fingers."""
import hashlib
import json
import time

import numpy as np

from geometry.corner_bank import RIGHT_ORDER, RIGHT_REMOVE, START, make_bank
from simulation.corner_bank import CACHE, FREQ, partition, filename, reduce_frequency
from simulation.tunable_pngf import extend, TunableTable

EXTRA = 'right_fingers_v1'


def mapping(bank):
    fixed,variable = partition(bank)
    groups = []
    for ids in bank.right_groups:
        if len(ids)<10:
            raise ValueError('Missing right-hand tooth')
        edges = np.flatnonzero(np.isin(bank.layout.ends,ids).any(1))+2
        groups.append(edges)
    currents = np.concatenate(groups)
    if len(np.unique(currents))!=len(currents):
        raise ValueError('Unexpected shared tooth basis')
    rows = np.searchsorted(fixed,currents)
    np.testing.assert_array_equal(fixed[rows],currents)
    ends = np.cumsum([0]+list(map(len,groups)))
    counts = [int(ends[max(0,n-2)]) for n in RIGHT_REMOVE]
    key = hashlib.sha256(json.dumps([bank.identity,RIGHT_ORDER,RIGHT_REMOVE,rows.tolist()]).encode()).hexdigest()
    return rows,counts,key


def prepare(bank,frequencies=FREQ,gpu=False,folder=CACHE):
    from simulation.hybrid_trial_41x40 import cuda_backend
    xp,handles = cuda_backend() if gpu else (np,[])
    fixed,variable = partition(bank)
    rows,counts,key = mapping(bank)
    if json.loads((folder/'verification.json').read_text())['identity']!=bank.identity:
        raise ValueError('Original 6-BV cache mismatch')
    out = folder/EXTRA
    out.mkdir(exist_ok=True)
    print('Additional constraints',counts,flush=True)
    for f in frequencies:
        hz = round(f*1e9)
        path = out/filename(hz)
        marker = path.with_suffix('.json')
        if marker.exists() and path.exists():
            if json.loads(marker.read_text())['key']!=key:
                raise ValueError('Wrong constraint table')
            continue
        start = time.monotonic()
        data,err = reduce_frequency(folder,hz,xp,bank.g,bank.settings,fixed,variable,
                                    extension=lambda ff,fd,ref,*_:extend(ff,fd,ref,rows,xp))
        if gpu:
            xp.get_default_memory_pool().free_all_blocks()
        if not np.isfinite(data).all():
            raise ValueError('Nonfinite right finger table')
        temp = path.with_suffix('.gpu.tmp' if gpu else '.tmp')
        with temp.open('wb') as stream:
            np.save(stream,data)
        temp.replace(path)
        marker.write_text(json.dumps(dict(key=key,error=err)))
        print(f,round(time.monotonic()-start,2),err,flush=True)

def table(folder,hz):
    return TunableTable(folder/filename(hz),folder/EXTRA/filename(hz))


def validate(bank,folder=CACHE):
    from simulation.corner_bank import direct, ids_for
    from simulation.hybrid_pngf import response
    _,counts,key = mapping(bank)
    out = folder/EXTRA
    errors = {}
    for f in FREQ:
        p = out/filename(f*1e9)
        meta = json.loads(p.with_suffix('.json').read_text())
        if meta['key']!=key or not 0<=meta['error']<2e-6:
            raise ValueError(f'Wrong upper-right response at {f} GHz')
        errors[f] = meta['error']
    var = partition(bank)[1]
    state = (*START[:8],1,9)
    mask = bank.initial.copy()
    mask[8,1] = True
    ids = ids_for(bank,var,mask,state)
    checks = {}
    for f,ref,res in direct(bank,folder,mask,state,(4.,5.5,7.125,16.5)):
        pred = response(table(folder,f*1e9),ids)
        error = float(np.max(abs(pred-ref)))
        print('Direct',f,error,res,flush=True)
        if not error<2e-6:
            raise ValueError(f'Bad extended table {f} GHz')
        checks[f] = dict(error=error,residual=res)
    info = dict(key=key,identity=bank.identity,counts=counts,checks=checks,errors=errors,
                bytes=(len(var)+2+counts[-1])*counts[-1]*16+128)
    (out/'verification.json').write_text(json.dumps(info,indent=2))


def check(folder,settings):
    marker = folder/EXTRA/'verification.json'
    if not marker.is_file():
        raise ValueError('请先运行 python -m simulation.corner_split 完成右上支路扩展与校验')
    meta = json.loads(marker.read_text())
    if (meta['identity']!=settings['identity'] or len(meta['checks'])!=4
            or any(not (0<=v['error']<2e-6 and 0<=v['residual']<1e-6) for v in meta['checks'].values())
            or any(not 0<=meta['errors'].get(str(f),np.inf)<2e-6 or
                   (folder/EXTRA/filename(f*1e9)).stat().st_size!=meta['bytes'] for f in FREQ)):
        raise ValueError('右上支路扩展表未通过校验')
    return meta


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',action='store_true')
    bank = make_bank()
    prepare(bank,gpu=parser.parse_args().gpu)
    validate(bank)

