"""Screen compensating pixel deletions for a specified four-corner seed."""
import hashlib
import json
from pathlib import Path

import numpy as np

from geometry.corner_bank import make_bank,model_settings
from optimization.corner_moves import change,CornerState,corner_for,WINDOWS
from simulation.corner_bank import CACHE,SEED,FREQ,ids_for,partition
from simulation.corner_split import table, mapping


def pair_folder(folder,bank,mask,start):
    key = hashlib.sha256(mapping(bank)[2].encode()+np.packbits(mask).tobytes()+bytes(start)).hexdigest()
    return folder/'split_pairs'/key


def save_options(folder,bank,mask,start,key,options):
    location = pair_folder(folder,bank,mask,start)
    location.mkdir(exist_ok=True,parents=True)
    path = location/f'{key}.json'
    path.write_text(json.dumps(dict(identity=bank.identity,options=options),indent=2))


def suggestions(folder,bank,mask,start):
    # Projected gains only determine trial order. Each combination is solved
    # again on the current mask including changes accepted in previous steps.
    scheduled = {region:[] for region in WINDOWS}
    for path in sorted(pair_folder(folder,bank,mask,start).glob('*.json')):
        data = json.loads(path.read_text())
        if data['identity']!=bank.identity:
            raise ValueError('Wrong four-corner pairing data')
        for row in data['options']:
            key = row['key']
            corner = corner_for(key)
            _,a,b = WINDOWS[corner]
            points = [v for f,v in row['s21_db'].items() if a<=float(f)<=b]
            scheduled[corner].append((max(points)+np.mean(points),key,tuple(row['cell'])))
    pairs = []
    for i in range(3):
        for region in ('UR','LR','UL','LL'):
            options = sorted(scheduled[region])
            if i<len(options):
                _,key,cell = options[i]
                pairs.append((key,cell))
    return pairs


def screen(bank,key,grid=SEED):
    from simulation.corner_search_model import CornerModel
    with np.load(grid) as data:
        np.testing.assert_array_equal(data['frequencies_ghz'],FREQ)
        info = json.loads(str(data['summary']))
        settings = info.get('model_settings') or info['geometry']['model_settings']
        start = tuple(settings['lc_elements'])
        mask = data['mask'].astype(bool)
        base = 20*np.log10(abs(data['scattering'][:,:,0]))
    if settings!=model_settings(bank,start):
        raise ValueError('The starting geometry does not match the corner bank')
    state = change(start,(key,))
    if state==start:
        raise ValueError('Parameter already at requested level')
    model = CornerModel(settings)
    topology = model.topology(bank.g)
    locked = set(model.locked_cells(bank.g))
    variable = partition(bank)[1]
    ids = ids_for(bank,variable,mask,state)
    owners = bank.layout.owners[bank.layout.ends[variable[ids[ids<len(variable)]]-2]]
    cells = {}
    for i in np.flatnonzero(mask):
        cell = tuple(map(int,np.unravel_index(i,mask.shape)))
        if cell in locked:
            continue
        remove = np.flatnonzero((owners==i).any(1))
        if len(remove):
            trial = mask.copy()
            trial[cell] = False
            if topology.inspect(trial).valid:
                cells[cell] = remove
    pb = base[(np.array(FREQ)>=7.125)&(np.array(FREQ)<=8.4)]
    keep = {}
    for f in (7.125,8.4,8,7.7625,8.08125,7.44375,4,12.5,12,5,5.5,6,16,16.5,17,3.9,4.1,11,11.5):
        if not cells:
            break
        t = table(CACHE,f*1e9)
        freq = CornerState(t,ids)
        # Remove each pixel from the same changed winding without committing.
        observe = t.observe[:,ids]@freq.inverse
        for cell,rm in list(cells.items()):
            pivot = freq.inverse[np.ix_(rm,rm)]
            delta = observe[:,rm]@np.linalg.solve(pivot,freq.current[rm])
            s = freq.scattering-delta
            a,b = 20*np.log10(abs(s[:,0]))
            rejected = ((7.125<=f<=8.4 and (a>max(-15,pb[:,0].max())+1e-7 or b<min(-1.5,pb[:,1].min())-1e-7))
                        or (f in (12,12.5) and b>max(-20,base[FREQ.index(f),1])+1e-7)
                        or (f==4 and b>-20))
            if rejected:
                del cells[cell]
            else:
                keep.setdefault(cell,{})[f] = float(b)
        print(key,f,len(cells),flush=True)
        del freq,t
    return mask,start,[dict(key=key,cell=cell,s21_db=keep[cell]) for cell in cells]


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('codes',type=int,nargs='+',help='10 × parameter index + option index, e.g. 2 21 62')
    parser.add_argument('--grid',type=Path,default=SEED)
    args = parser.parse_args()
    bank = make_bank()
    for code in args.codes:
        mask,start,options = screen(bank,code,args.grid)
        save_options(CACHE,bank,mask,start,code,options)
        print(code,len(options),options[:1],flush=True)
