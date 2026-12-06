"""Compare the same feature update under fixed and learned full-TRAIN fusion."""
from scripts.emotic.d9_cocoer_eight_metrics import summarize as summarize_prefixes


METHODS = ('fixed_off', 'gate_off', 'fixed_on', 'gate_on')
CONTRASTS = {
    'fixed_on_minus_fixed_off': {'fixed_on': 1., 'fixed_off': -1.},
    'gate_on_minus_gate_off': {'gate_on': 1., 'gate_off': -1.},
    'gate_on_minus_fixed_on': {'gate_on': 1., 'fixed_on': -1.},
    'gate_off_minus_fixed_off': {'gate_off': 1., 'fixed_off': -1.},
    'interaction': {'gate_on': 1., 'gate_off': -1., 'fixed_on': -1., 'fixed_off': 1.},
}


def summarize(heads, draws=400):
    """Bootstrap all contrasts from the same paired original-image draws."""
    return summarize_prefixes(heads, draws, methods=METHODS, contrasts=CONTRASTS, with_teacher=False)
