"""Generate disconnected M1 patterns at the existing dispersed, cached BV positions."""
from dataclasses import replace,asdict
from geometry.seed_files import seed_grid, seed_image
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from geometry.pixel_design import ROOT
from desktop.model_selection import resolve_model
from optimization.bv_random_seed import PROFILES,save_seed,save_overview


def generate(source_index,output,seed=2026120200):
    records=json.loads(Path(source_index).read_text(encoding='utf-8'))
    roots={name:ROOT/result for name,_,result in PROFILES}
    result=[]
    for ordinal,record in enumerate(records):
        if record['profile'] not in roots:
            continue
        source=Path(record['path'])
        data=json.loads(seed_grid(source).read_text(encoding='utf-8'))
        g=data['geometry'];model=resolve_model(seed_grid(source),g)
        model.check_cache(g)
        actual_seed=seed+ordinal
        with TemporaryDirectory() as temp:
            generated=model.generate_seed(g,Path(temp)/'seed',seed=actual_seed,require_connected=False)
            drawn=json.loads(generated.read_text(encoding='utf-8'))
        mask=np.asarray(drawn['grid'],bool)
        topology=replace(model.topology(g),require_connected=False).validate(mask)
        info=dict(drawn['generation'],topology=asdict(topology),
                  minimum_BV_centre_spacing_mm=record['minimum_BV_centre_spacing_mm'],
                  spacing_fraction_of_short_side=.38,source_cached_positions=str(seed_grid(source)))
        folder=(roots[record['profile']]/'随机初始版图'/'不连通'/f'分散BV_{record["via_count"]}个'/
                f'随机{record["number"]:03d}')
        if folder.exists():
            existing=json.loads(seed_grid(folder).read_text(encoding='utf-8'))
            if (existing['generation']['seed']!=actual_seed or not np.array_equal(existing['grid'],mask)
                    or existing['model_settings']['vias']!=data['model_settings']['vias']):
                raise FileExistsError('Existing disconnected seed differs; refusing overwrite')
            if not (folder/'说明.md').exists():
                (folder/'说明.md').write_text('P1–P2无M1直通；BV分散位置沿用已有缓存，各BV接入至少一侧端口。未清理孤岛、未开始优化。精确几何见CSV，缓存见cache_ready.json。\n',encoding='utf-8')
        else:
            save_seed(g,folder,actual_seed,record['via_count'],prepared=(mask,data['model_settings']['vias'],info))
        selected=resolve_model(seed_grid(folder),g)
        assert selected.settings==model.settings
        selected.check_cache(g)
        assert not replace(selected.topology(g),require_connected=False).validate(mask).connected
        ready=json.loads((source/'cache_ready.json').read_text(encoding='utf-8'))
        ready.update(source_grid=str(seed_grid(folder)),source_cache_ready=str(source/'cache_ready.json'),
                     initial_mask_simulated=False,note='Existing position-specific cache reused; new disconnected mask not simulated')
        (folder/'cache_ready.json').write_text(json.dumps(ready,ensure_ascii=False,indent=2),encoding='utf-8')
        result.append(dict(profile=record['profile'],via_count=record['via_count'],number=record['number'],
                           path=str(folder),**info))
        print(f'{len(result)}/{len(records)}: {record["profile"]}, {record["via_count"]} BV',flush=True)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    (output/'index.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# BV disconnected starting layouts','', 'Existing BV positions/caches reused. P1-P2 M1 disconnected; all BVs attached to a port network. No EM sweep or optimization started.','']
    lines += [f'- {r["profile"]} / {r["via_count"]} BV / #{r["number"]}: [layout](<{seed_image(r["path"]).as_posix()}>)' for r in result]
    (output/'index.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for number in (1,2,3):save_overview(result,output,number)
    return result


if __name__=='__main__':
    generate(ROOT/'output/dispersed_bv_seeds_2026120110/index.json',ROOT/'output/disconnected_bv_seeds_20261202')
