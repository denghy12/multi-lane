"""Refit visual gates using the fixed sevenfold teacher of G, never its visual weights."""
import argparse
from pathlib import Path
import numpy as np
from scripts.emotic import d9_vi_schedules as vi
from scripts.emotic.d9_vi_schedules import teacher, read, require_digest, write_json
from scripts.emotic.d9_stack_protocol import SCHEDULES

NAME = 'b5legacy'
BASE = Path('output/d9_k7_legacy/seed1')
ARCHIVE = Path('../multi-lane-main-d9-vi-repair/output/d9_vi_repair/seed1')


def compare_cohort(new, ref, formal):
    rows = new['rows']
    check = new['fold'] >= 0
    if formal:
        np.testing.assert_array_equal(np.sort(rows), np.sort(ref['rows']))
        assert check.all()
    else:
        assert np.isin(rows, ref['rows']).all()
    np.testing.assert_array_equal(new['fold'][check], ref['fold'][check])
    np.testing.assert_array_equal(new['y'][rows], ref['y'][rows])


def verify_teacher(out, t):
    ref = ARCHIVE/'G/teacher'/f'task{t}.npz'
    q = out/'strict/teacher'/f'task{t}.npz'
    a, b = [read(path.with_suffix('.json')) for path in (ref,q)]
    for path, meta in [(ref,a),(q,b)]:
        require_digest(path, meta['sha256'])
    for key in ('folds','kind','task','people','temperature'):
        if a[key] != b[key]:
            raise ValueError(f'Changed teacher {key} in task {t}')
    with np.load(ref) as old, np.load(q) as new:
        for key in ('ids','face','slot','q'):
            np.testing.assert_array_equal(new[key], old[key])


def summarize(run):
    result = {}
    title = '关闭 CVC 与完整方法对照' if NAME == 'b5nocvc' else '历史训练配置与七折 G 组对照'
    lines = [f'# EMOTIC B5-C3 · seed 1 · {title}', '',
             '固定同一批原图、折划分与图文教师。重新训练三路和视觉门控。', '',
             '| 数据 | 阶段 | 本次未修正 | 本次图文修正 | 原 G | 修正后相对原 G |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for split, n in [('val',2397), ('test',5368)]:
        summary = read(run.out/f'{split}_metrics.json')
        ref = read(ARCHIVE/f'formal/{split}_summary.json')
        rows = summary['stages']
        assert len(rows) == len(ref['stages']) == 8 and rows[-1]['people'] == n
        scores = []
        for t, (row, old) in enumerate(zip(rows,ref['stages'])):
            require_digest(run.out/f'{split}_predictions/task{t}.npz',row['prediction_sha256'])
            assert t == row['task'] == old['task'] and row['people'] == old['people']
            scores.append([row['metrics'][key]['mAP'] for key in ('original','corrected')] +
                          [old['metrics']['G']['mAP']])
        avg = np.mean(scores,axis=0)
        np.testing.assert_allclose(avg[:2],[summary['aggregate'][k]['average_mAP']
                                          for k in ('original','corrected')])
        np.testing.assert_allclose(avg[2],ref['aggregate']['G']['mean_stage_mAP'])
        result[split] = dict(current=summary['aggregate'], reference=ref['aggregate']['G'],
                            final_delta=scores[-1][1]-scores[-1][2], average_delta=avg[1]-avg[2])
        for t,(plain,new,old) in enumerate([*scores,avg]):
            label = f'Task {t}' if t<8 else '八阶段平均'
            lines.append(f'| {split} | {label} | {plain:.4f} | {new:.4f} | {old:.4f} | {new-old:+.4f} |')
    write_json(run.out/'comparison.json',result)
    (run.out/'comparison.md').write_text('\n'.join(lines)+'\n')
    print(result,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('smoke','formal'))
    parser.add_argument('phase',choices=('val','test'))
    global NAME, BASE
    parser.add_argument('--no-cvc', action='store_true')
    args = parser.parse_args()
    if args.no_cvc:
        NAME = 'b5nocvc'
        BASE = Path('output/d9_k7_nocvc/seed1')
    vi.SIZES[NAME] = SCHEDULES[NAME]
    vi.SOURCE = BASE
    vi.ROOT = BASE/'correction'/args.mode
    vi.configure(NAME)
    run = vi.Run(NAME,args.mode)
    if args.phase == 'test':
        if args.mode != 'formal' or not run.lock.exists():
            raise ValueError('Test requires formal validation')
        teacher.FITS = ARCHIVE/'teachers'
        run.evaluate('test')
        summarize(run)
        return
    if run.lock.exists():
        if read(run.lock) != run.identity():
            raise ValueError('Locked run changed')
        return
    teacher.FITS.mkdir(parents=True,exist_ok=True)
    run.prepare()
    for t in run.tasks:
        name = f'cohort{t}.npz'
        with np.load(teacher.FITS/name) as new, np.load(ARCHIVE/'teachers'/name) as ref:
            compare_cohort(new,ref,args.mode=='formal')
    # prepare() writes its cohort only under BASE. All archived inputs are read-only.
    teacher.FITS = ARCHIVE/'teachers'
    for t in run.tasks:
        run.fit_gate(t)
        verify_teacher(run.out,t)
    run.evaluate('val')


if __name__ == '__main__':
    main()
