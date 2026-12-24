"""Sequential, resumable preparation/verification of the 36 positioned BV caches."""
from geometry.seed_files import seed_grid
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.linalg import solve

from geometry.backside_via import selected_layout
from geometry.pixel_design import ROOT
from optimization.mom_pixel_updates import PixelNetwork
from simulation.multi_bv_pngf import (MultiBVStore,MultiBVNetwork,build,settings_from_seed,table_directory,fingerprint)
from simulation.prepare_bv_sir import read_pdk,DEFAULT_TECH


def write_json(path,data):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)


def verify(table,g,settings,seed_mask):
    """Same-basis direct assembly and low-rank consistency, plus reciprocity/passivity."""
    frequencies = [.5e9,8.5e9,20e9]
    mask = np.zeros_like(seed_mask)
    middle = g['rows_y']//2
    mask[middle,:] = True
    r,p = g['optimization_region'],g['pixel_size']
    for x,y in settings['centres_mm']:
        row,col = int(round((y-r['y_min'])/p-.5)),int(round((x-r['x_min'])/p-.5))
        mask[min(row,middle):max(row,middle)+1,col] = True
    with MultiBVStore(table,g,settings) as store:
        direct = MultiBVNetwork(selected_layout(store.layout,mask),g,settings)
        expected = np.asarray([direct.solve(f) for f in frequencies])
        network = PixelNetwork(store,frequencies,mask)
        error = float(abs(network.current_result()-expected).max())
        # Add a non-fixed pixel on a main-line edge, then check the reassembled model.
        # The fixed contact area is always present independently of the mask.
        for row,col in np.ndindex(mask.shape):
            if not mask[row,col] and abs(row-middle)==1:
                proposal = network.propose_flip(row,col)
                changed_direct = MultiBVNetwork(selected_layout(store.layout,proposal[0]),g,settings)
                changed = np.asarray([changed_direct.solve(f) for f in frequencies])
                lowrank_error = float(abs(network.result(proposal)-changed).max())
                break
        else:
            raise ValueError('Could not construct validation flip')
        del network,direct,changed_direct
        gc.collect()
        # Also exercise the actual full random starting pattern at 8.5 GHz.
        ids=np.sort(np.r_[store.fixed,store.ids(seed_mask)])
        z=store.port_table(8.5e9).raw(ids,ids)
        drive=np.zeros((len(ids),2),complex)
        drive[:2]=2*np.sqrt(store.ref)*np.eye(2)
        actual=np.eye(2)-np.sqrt(store.ref)*solve(z,drive,assume_a='gen')[:2]
        actual_fast = PixelNetwork(store,[8.5e9],seed_mask).current_result()[0]
        actual_error = float(abs(actual-actual_fast).max())
        sv = max(float(np.linalg.svd(s,compute_uv=False).max()) for s in (*expected,actual))
        reciprocity = max(float(abs(s-s.T).max()) for s in (*expected,actual))
        report = dict(validated=True,model_identity=store.manifest['identity'],
            sparse_mask_frequencies_ghz=[.5,8.5,20],actual_seed_frequency_ghz=8.5,
            direct_max_complex_s_error=error,low_rank_direct_error=lowrank_error,
            actual_seed_max_complex_s_error=actual_error,max_singular_value=sv,reciprocity_error=reciprocity,
            sparse_mask_validation='fresh integral assembly on the selected fixed pulse basis',
            actual_seed_validation='independent dense solve of cached selected impedance; no reintegration',
            mesh_subdivision=1,ads_validated=False,full_3d_validated=False)
        if not np.isfinite([error,lowrank_error,actual_error,sv,reciprocity]).all() or max(error,lowrank_error,actual_error)>1e-7 or sv>1+1e-6 or reciprocity>1e-7:
            report['validated']=False
            raise ValueError(f'Multi-BV verification failed: {report}')
        np.savez_compressed(Path(table)/'verification_samples.npz',
            sparse_mask=mask,frequencies_hz=frequencies,scattering=expected,
            actual_seed_mask=seed_mask,actual_seed_frequency_hz=8.5e9,actual_seed_scattering=actual)
        return report


def prepare_one(grid,tech=DEFAULT_TECH):
    grid = Path(grid)
    data = json.loads(grid.read_text(encoding='utf-8'))
    g = data['geometry']
    settings = settings_from_seed(data,read_pdk(tech))
    table = table_directory(g,settings)
    identity = fingerprint(g,settings)
    source_hash = hashlib.sha256(grid.read_bytes()).hexdigest()
    marker = table/'verification.json'
    manifest = build(table,g,settings)
    if marker.is_file():
        verification = json.loads(marker.read_text(encoding='utf-8'))
        if verification.get('model_identity')!=identity or not verification.get('validated'):
            raise ValueError('Verification marker does not match the cache')
    else:
        verification = {}
    if verification.get('source_grid_sha256')!=source_hash:
        try:
            verification = verify(table,g,settings,np.asarray(data['grid'],bool))
        except ValueError as exc:
            if 'reused_planar_identity' not in manifest or marker.exists():
                raise
            write_json(table/'rebuild_reason.json',dict(reason=str(exc),action='fresh full-area integration; verification tolerance unchanged'))
            manifest=build(table,g,settings,reuse_planar=False,force=True)
            verification=verify(table,g,settings,np.asarray(data['grid'],bool))
        verification['source_grid'] = str(grid)
        verification['source_grid_sha256'] = source_hash
        write_json(marker,verification)
    record = dict(status='ready',source_grid=str(grid),table=str(table),identity=identity,
        via_count=len(settings['centres_mm']),model_settings=settings,
        table_bytes=manifest['table_bytes'],verification=verification,
        note='Cache ready for PixelNetwork and unified desktop model selection; manual Start required')
    write_json(grid.parent/'cache_ready.json',record)
    return record


def prepare_library(index,report,tech=DEFAULT_TECH):
    records = json.loads(Path(index).read_text(encoding='utf-8'))
    results = []
    started = time.time()
    for number,record in enumerate(records,1):
        grid = seed_grid(record['path'])
        progress = dict(status='running',total=len(records),completed=len(results),
                        current_grid=str(grid),started_epoch=started,results=results)
        write_json(report,progress)
        print(f'[{number}/{len(records)}] {record["profile"]} / {record["via_count"]} BV / #{record["number"]}',flush=True)
        env = dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUTF8='1')
        command = [sys.executable,'-B','-m','simulation.prepare_bv_library','--one',str(grid),'--tech',str(tech)]
        log_path=Path(report).parent/(Path(report).stem+f'_{number:02d}.log')
        try:
            with log_path.open('w',encoding='utf-8') as log:
                subprocess.run(command,cwd=ROOT,env=env,check=True,stdout=log,stderr=subprocess.STDOUT,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            result = json.loads((grid.parent/'cache_ready.json').read_text(encoding='utf-8'))
        except Exception as exc:
            write_json(report,dict(progress,status='error',error=str(exc),error_log=str(log_path)))
            raise
        results.append(dict(profile=record['profile'],number=record['number'],**result))
        write_json(report,dict(progress,completed=len(results),results=results))
    info = dict(status='completed',total=len(records),completed=len(results),results=results,
                elapsed_seconds=time.time()-started,ads_validated=False,optimizer_started=False)
    write_json(report,info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--one',type=Path)
    parser.add_argument('--index',type=Path,default=ROOT/'output/dispersed_bv_seeds_2026120110/index.json')
    parser.add_argument('--report',type=Path,default=ROOT/'output/dispersed_bv_cache_queue_20261201.json')
    parser.add_argument('--tech',type=Path,default=DEFAULT_TECH)
    args = parser.parse_args()
    if args.one:
        result = prepare_one(args.one,args.tech)
        print(json.dumps(dict(status='ready',identity=result['identity'],bytes=result['table_bytes']),ensure_ascii=True),flush=True)
    else:
        result = prepare_library(args.index,args.report,args.tech)
        print(f'Completed {result["completed"]} verified BV caches',flush=True)


if __name__=='__main__':
    main()
