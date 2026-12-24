"""Apply archived CocoER geometry to SCRFD boxes stored for BoLD."""
import runpy
from .common import ROOT, Path, records, write


def main():
    geom=runpy.run_path(str(Path('../CODE_DDP-benchmark-cocoer-gpu-preprocess')/
                            'benchmarks/emotic_mlcil/methods/cocoer_ft/head_geometry.py'))
    heads,missing,rel={},{},[]
    for split in ['train','val']:
        for r in records(split):
            w,h,key=r['image_width'],r['image_height'],r['sample_id']
            body=geom['clip_box'](w,h,r['body_bbox'])
            assert body
            for f in r['detected_faces']:
                face=geom['clip_box'](w,h,f['bbox'])
                if face and geom['source_match'](body,face):
                    heads[key]=face
                    if split=='train':
                        rel.append(geom['relative_geometry'](body,face))
                    break
            else:
                missing[key]=(w,h,body)
    median=geom['median_relative_geometry'](rel)
    for key,meta in missing.items():
        heads[key]=geom['project_relative_geometry'](*meta,median)
    assert len(heads)==10375 and all(heads.values())
    print('train geometry',len(rel),'fallback',len(missing),flush=True)
    write(ROOT/'assets/heads.json',dict(heads=heads,median=median,fallback=list(missing)))


if __name__=='__main__':
    main()
