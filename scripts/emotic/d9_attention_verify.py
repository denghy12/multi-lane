"""Replay every sealed score triplet against native logits and audit paired contrasts."""
import json
from pathlib import Path
import numpy as np
import torch
from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_attention_capture import CFG,OUT
from scripts.emotic.d9_attention_fit import METHODS,SOURCES
from scripts.emotic.d9_attention_eval import check_seal
from scripts.emotic.d9_summary_readout import load_stage,metrics
from scripts.emotic.d9_task_patch_readout import mix_heads
from scripts.emotic.evaluate_d9_relation import write_json


def run():
    torch.set_num_threads(2)
    check_seal()
    for p,h in read(OUT/'complete.json')['hashes'].items():
        require_digest(Path(p),h)
    rows, replays = {},0
    for split in ('val','test'):
        summary=read(OUT/f'{split}_summary.json')
        for name in SOURCES:
            src=Path(CFG['sources'][name]['path'])
            direction_rows=[]
            for task in range(8):
                path=OUT/name/split/f'task{task}.npz'
                row=read(path.with_suffix('.json'))
                require_digest(path,row['predictions_sha256'])
                base=load_stage(src,Path(CFG['cache'])/name/'features',split,task,False,current_only=False)
                with np.load(path) as z:
                    np.testing.assert_array_equal(z['person_ids'],base.person_ids)
                    np.testing.assert_array_equal(z['image_ids'],base.ids)
                    for m in METHODS:
                        replay=mix_heads(base,torch.from_numpy(z['scores_'+m]),'own')
                        np.testing.assert_array_equal(replay.numpy(),z[m])
                        np.testing.assert_allclose(metrics(replay,base.targets)['per_class_ap'],
                                                   row['metrics'][m]['per_class_ap'],atol=1e-10,rtol=0)
                        replays+=1
                direction_rows.extend((r['view'],r['high']-r['low'],r['spread']) for r in row['direction'][f'attention/{task}'])
            r=summary[name]
            # No repeated old heads: count each task once on its introduction-stage population.
            groups={}
            for v in ('person','face'):
                d=np.array([delta for view,delta,span in direction_rows if view==v and span>1e-7])
                groups[v]=dict(positive=int((d>0).sum()),groups=len(d),median_gap=float(np.median(d)))
            rows[name+'/'+split]=dict(direction_top_minus_bottom=groups,
                attention_minus_fixed={k:r['attention'][k]-r['fixed'][k] for k in ('final','average')},
                attention_minus_metadata={k:r['attention'][k]-r['metadata'][k] for k in ('final','average')},
                attention_minus_swap={k:r['attention'][k]-r['attention_only_swap_mean'][k] for k in ('final','average')})
    path=OUT/'verification.json'
    write_json(path,dict(replays=replays, rows=rows, comparison='per-class AP and exact logits'))
    print(json.dumps(read(path),indent=2))


if __name__=='__main__':
    run()
