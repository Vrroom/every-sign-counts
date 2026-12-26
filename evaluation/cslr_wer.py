""" Scores the per-window predictions of evaluation/cslr.py with WER and segment IoU, using the CSLR2 code in third_party/cslr2 """
from collections import defaultdict

import numpy as np

from third_party.cslr2.cslr_metrics import levenstein, pred_filter, segment_iou
from third_party.cslr2.synonyms import fix_synonyms_dict, synonym_combine
from data import release_dataset

SYNONYMS_DB = release_dataset.ANNOTATIONS_DB  # its synonyms table gives every sign its synonym class
BACKGROUND = ['no annotation']  # the label of a window with no sign
REFERENCES = ('all', 'clip')  # which marks are the target: 'all' marks | 'clip', only the marks bound to a dictionary sign
TAU       = 0.0  # a window whose top score is below TAU counts as no sign
MIN_COUNT = 5  # a predicted sign must last at least MIN_COUNT scored windows
STRIDE    = 2  # every STRIDE-th window is scored


def load_synonyms (path, class_index) :
    """ Returns {hash: [hashes of its synonym class]} for every class in class_index, from the synonyms table of the db at path """
    classes = release_dataset.synonym_classes(path)
    synonyms = {}
    for members in classes :
        members = [h for h in members if h in class_index]
        for h in members :
            assert h not in synonyms, f'(load_synonyms): {h} is in two synonym classes'
            synonyms[h] = list(members)
    missing = set(class_index) - set(synonyms)
    assert not missing, f'(load_synonyms): {len(missing)} classes are in no synonym class, e.g. {sorted(missing)[:3]}'
    return fix_synonyms_dict(synonyms)


def combine_unit_predictions_using_synonyms (unit, synonyms, stride) :
    """
    Returns (labels, probs) with one entry per scored window of the unit: the window's top-1 class as [hash], and its probability.

    With synonyms given, the probabilities of synonyms among the window's top-5 are added up before the top-1 is taken.
    A window with no prediction gets the label BACKGROUND and probability 0.0.
    """
    labels, probs = [], []
    for window in unit['windows'][::stride] :
        if not window :
            labels.append(list(BACKGROUND))
            probs.append(0.0)
            continue
        hashes = np.array([entry['hash'] for entry in window])
        scores = np.array([entry['score'] for entry in window])
        if synonyms is not None :
            scores, hashes = synonym_combine(hashes, scores, synonyms)
        labels.append([str(hashes[0])])
        probs.append(float(scores[0]))
    return labels, probs


def normalize_title (text) :
    """ Returns text in lower case, with '-' as a space and repeated spaces removed. Example: 'Calm-Down  Now' -> 'calm down now' """
    return ' '.join(text.lower().replace('-', ' ').split())


def hashes_by_title (hashes, titles) :
    """ Returns {normalized title: set of the class hashes with that title} """
    out = defaultdict(set)
    for h, t in zip(hashes, titles) :
        out[normalize_title(t)].add(h)
    return dict(out)


def acceptable_hashes_per_gt_token (tokens, by_title, class_index, reference) :
    """ Returns one sorted list of acceptable class hashes per gt token """
    assert reference in REFERENCES, f'(acceptable_hashes_per_gt_token): reference must be one of {REFERENCES}, got {reference!r}'
    out = []
    for token in tokens :
        if reference == 'clip' and token['sign_kind'] != 'clip' :
            continue
        acceptable = set(by_title.get(normalize_title(token['gloss']), set()))
        if token['sign_kind'] == 'clip' and token['sign_id'] in class_index :
            acceptable.add(token['sign_id'])
        out.append(sorted(acceptable))
    return out


def unit_scores (unit, synonyms, by_title, class_index, reference, tau, min_count, stride) :
    """
    Scores one caption unit. Returns (edit distance, number of gt tokens, IoU, recall, predicted segments, target).

    predicted segments is [{'labels': [hash, ...], 'start': window, 'end': window}], in window indices of the unit.
    target is the list that acceptable_hashes_per_gt_token returns.
    IoU and recall are None for a unit with no gt token.
    """
    labels, probs = combine_unit_predictions_using_synonyms(unit, synonyms, stride)
    predicted, starts, ends = pred_filter(labels, frame_wise_probs=probs, bg_class=BACKGROUND, synonyms=synonyms,
                                          tau=tau, min_count=min_count, merge_consecutive=False, return_all=True, stride=stride)
    segments = [{'labels': list(labels_), 'start': int(start), 'end': int(end)} for labels_, start, end in zip(predicted, starts, ends)]
    target = acceptable_hashes_per_gt_token(unit['tokens'], by_title, class_index, reference)
    distance, n_target = levenstein(predicted, target, norm=False, synonyms=synonyms)
    if not target :
        return distance, n_target, None, None, segments, target
    iou, recall = segment_iou(predicted, target, synonyms=synonyms, return_recall=True)
    return distance, n_target, iou, recall, segments, target


def corpus_scores (units, synonyms, by_title, class_index, reference, tau, min_count, stride) :
    """
    Scores all units. Returns (summary, records):

       summary: {'wer', 'distance', 'target_tokens', 'miou', 'recall', 'units'}
       records: {unit: {'predicted', 'target', 'distance', 'n_target', 'iou', 'recall'}}

    WER is the total edit distance over the total number of gt tokens.
    mIoU and recall are means over the units that have a gt token.
    """
    total_distance, total_target, scored = 0.0, 0, 0
    ious, recalls, records = [], [], {}
    for key, unit in units.items() :
        distance, n_target, iou, recall, predicted, target = unit_scores(unit, synonyms, by_title, class_index, reference, tau, min_count, stride)
        records[key] = {'predicted': predicted, 'target': target, 'distance': float(distance), 'n_target': int(n_target), 'iou': iou, 'recall': recall}
        if n_target == 0 :
            continue
        total_distance += distance
        total_target += n_target
        scored += 1
        ious.append(iou)
        recalls.append(recall)
    assert total_target > 0, f'(corpus_scores): no unit has a gt token under reference {reference!r}'
    summary = {
        'wer': total_distance / total_target,
        'distance': total_distance,
        'target_tokens': total_target,
        'miou': float(np.mean(ious)),
        'recall': float(np.mean(recalls)),
        'units': scored,
    }
    return summary, records


def scoring_inputs (hashes, titles, synonyms_db) :
    """ Returns (class_index, by_title, synonyms) for the run's classes, the three lookups that unit_scores reads """
    class_index = {h: i for i, h in enumerate(hashes)}
    by_title = hashes_by_title(hashes, titles)
    synonyms = load_synonyms(synonyms_db, class_index)
    return class_index, by_title, synonyms


def evaluate_units (units, class_index, by_title, synonyms, tau, min_count, stride) :
    """
    Returns (scores, records). Example:

       scores['clip']['synonyms_on']  -> {'wer': 0.865, 'miou': 0.137, 'units': 613, ...}
       records['clip']['synonyms_on'] -> {unit: {'predicted', 'target', 'distance', 'n_target', 'iou', 'recall'}}
    """
    out, records = {}, {}
    for reference in REFERENCES :
        out[reference], records[reference] = {}, {}
        for arm, arm_synonyms in (('synonyms_off', None), ('synonyms_on', synonyms)) :
            out[reference][arm], records[reference][arm] = corpus_scores(units, arm_synonyms, by_title, class_index, reference, tau, min_count, stride)
    return out, records
