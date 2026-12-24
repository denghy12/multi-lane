"""Prepare task-zero-only CCIM dictionaries, without validation images."""
import importlib.util
import os
import sys
from .common import BASE, ROOT, DATA, Path, spec, write, COUNTS
from .baseline import source


def prepare(p):
    module=importlib.util.spec_from_file_location('prepare_ccim',BASE/'scripts/emotic-mlcil/prepare_ccim_task0_dictionary.py')
    mod=importlib.util.module_from_spec(module)
    module.loader.exec_module(mod)
    cls=mod.EMOTIC
    def make(path,train,transform,input_mode,class_names):
        assert train
        return source(cls,'train',class_names,input_mode,transform)
    mod.EMOTIC=make
    mod.EMOTICMLCILDataModule._build_sample_ids=staticmethod(lambda data,split:data.sample_ids)
    dest=ROOT/'assets'/f'{p}_ccim.pth'
    if dest.exists():
        return
    config=dest.with_suffix('.yaml')
    write(config,spec(p,'B'))
    os.environ.update(CCIM_PLACES365_EXPECTED_SHA256='1cdcd7fe4d000755426d87581e5b4248fba5a018e1edcde97e11eef3dc0fd1e0',
                      CCIM_PLACES365_SOURCE='official Places365 Caffe asset + direct blob mapping with pool5 OpenCV audit')
    sys.argv=['prepare','--protocol',str(config),'--data-root',str(DATA),'--places365-checkpoint',
              '../baseline_sources/places365/resnet152_places365_pool5_v0.1.pth',
              '--ccim-source-root','../baseline_sources/ccim_official','--output',str(dest.with_suffix('.part')),'--workers','2']
    mod.main()
    dest.with_suffix('.part').replace(dest)


if __name__=='__main__':
    prepare(sys.argv[1])
