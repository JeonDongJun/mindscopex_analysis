"""Freeze the first-token endpoint for new labels and contexts before their model calls."""
import hashlib
import json

from build_ct_or_donor_transfer_20261127 import ANSWERS, OUT, world


NEW_CONTEXTS = (
    ('print_shop', 'the proof sheet', 'the packing docket', 'number of booklets', 'PRINT'),
    ('coastal_lab', 'the tray catalogue', 'the specimen register', 'number of sample tubes', 'COAST'),
)
NEW_ANSWERS = (613, 647, 682, 716, 754, 791, 823, 867, 894, 923, 956, 984)


def main():
    source = OUT / 'protocol.json'
    previous = json.loads(source.read_bytes())
    plan = {key: previous[key] for key in ('system', 'final_cap', 'random_seed')}
    worlds = [world(c, frame, i, 5 if j == 0 else 7, NEW_ANSWERS, k)
              for k, c in enumerate(NEW_CONTEXTS) for j, frame in enumerate(('double_negative', 'source_focus'))
              for i in range(len(NEW_ANSWERS))]
    assert len(worlds) == 48 and not set(NEW_ANSWERS) & set(ANSWERS)
    plan.update(experiment='ct_or_first_token_holdout_20261128', worlds=worlds,
                layer=20, layer_fractions=[20 / 23], anchor='fixed FINAL: prefill',
                primary_endpoint='first output token equals different-answer C/OFF donor first token',
                full_number_endpoint='exact full donor answer',
                donor_constraint='donor first digit distinct from the first digits of recipient gold and lure',
                primary_contrast='different-item C/OFF versus its norm-matched random on the same recipients',
                primary_cohort='TSP and originally correct trap recipients; baseline-correct CF tested separately',
                source_protocol_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    dst = OUT / 'first_token_holdout_protocol.json'
    raw = (json.dumps(plan, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    if dst.exists():
        assert dst.read_bytes() == raw
    else:
        dst.write_bytes(raw)
    print(json.dumps({'worlds': len(worlds), 'sha256': hashlib.sha256(raw).hexdigest()}))


if __name__ == '__main__':
    main()
