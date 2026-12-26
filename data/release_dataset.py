"""Readers of the public Every Sign Counts dataset and of the two small release artifacts beside it. Every annotation and video
an evaluation reads is opened through this file. ISL_ROOT/every-sign-counts holds annotations.db and videos/ as published (Hugging
Face dataset sc0072/every-sign-counts), ISL_ROOT/metadata/classes.json is the class list of the classifiers and
ISL_ROOT/metadata/sublocalization.json says which frames of each ISL-5K clip serve as its reference. Run as a command, it prints the size of each table and how many of
the files the evaluations read are missing.

Run from the repo root as: python -m data.release_dataset
"""
import json
import os
import os.path as osp
import sqlite3
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import isl_utils as iu
from data.corpus_store import ClipProvenance, CorpusEntry, CorpusStore

DATASET_DIR = osp.join(iu.ROOT, 'every-sign-counts')
ANNOTATIONS_DB = osp.join(DATASET_DIR, 'annotations.db')
CLASSES_JSON = osp.join(iu.METADATA_DIR, 'classes.json')
SUBLOCALIZATION_JSON = osp.join(iu.METADATA_DIR, 'sublocalization.json')
ISL_SPOT_VIDEO_DIR = 'videos/isl_spot'
BOUND_SIGN_KIND = 'clip'  # sign_kind of a mark bound to a dictionary sign; None for every other mark
NUM_CLASSES = 5570
ALL_ROUNDS = (1, 2, 3, 4, 5, 6,)

def open_db (db) :
    """A read-only sqlite3 connection to db, the annotations.db of the dataset."""
    assert osp.isfile(db), f'(open_db): {db} is not a file; the dataset is expected in {DATASET_DIR}'
    uri = Path(db).resolve().as_uri()
    return sqlite3.connect(f'{uri}?mode=ro', uri=True)


def dataset_path (relative_path) :
    """
    Returns the absolute path of a file of the dataset from its path in annotations.db

    Example: videos/dictionary/<hash>.mp4 -> $ISL_ROOT/every-sign-counts/videos/dictionary/<hash>.mp4
    """
    assert isinstance(relative_path, str) and relative_path != '', f'(dataset_path): expected a non-empty path string, got {relative_path!r}'
    assert not osp.isabs(relative_path), f'(dataset_path): expected a path relative to the dataset folder, got {relative_path!r}'
    path = osp.normpath(osp.join(DATASET_DIR, relative_path))
    assert path.startswith(DATASET_DIR + osp.sep), f'(dataset_path): {relative_path!r} leaves the dataset folder {DATASET_DIR}'
    return path


def isl_spot_units (db) :
    """
    Returns every caption unit of ISL-Spot with its marks, in id order, from the isl_spot_units and isl_spot_marks tables of db. 

    A unit is one subtitle cue of a news video: 
       
       {'id', 'video_hash', 'unit_idx', 'cap_start', 'cap_end', 'cap_text', 'tokens'}

    with cap_start and cap_end in seconds. 

    `tokens` are its marks in signing order:

       {'gloss', 't', ...}

    gloss is what the annotator wrote, t the marked instant in seconds.
    """
    con = open_db(db)
    unit_rows = con.execute('SELECT id, video_hash, unit_idx, cap_start, cap_end, cap_text FROM isl_spot_units ORDER BY id').fetchall()
    mark_rows = con.execute('SELECT submission_id, gloss, t, sign_id FROM isl_spot_marks ORDER BY submission_id, ord').fetchall()
    con.close()

    tokens = defaultdict(list)
    for unit_id, gloss, t, sign_id in mark_rows :
        sign_kind = BOUND_SIGN_KIND if sign_id else None
        tokens[unit_id].append({'gloss': gloss, 't': t, 'sign_id': sign_id or None, 'sign_kind': sign_kind})
    unit_ids = {row[0] for row in unit_rows}
    assert set(tokens) <= unit_ids, f'(isl_spot_units): {len(set(tokens) - unit_ids)} marks of {db} belong to no unit'

    units = []
    for unit_id, video_hash, unit_idx, cap_start, cap_end, cap_text in unit_rows :
        units.append({
            'id': unit_id,
            'video_hash': video_hash,
            'unit_idx': unit_idx,
            'cap_start': float(cap_start),
            'cap_end': float(cap_end),
            'cap_text': cap_text,
            'tokens': tokens[unit_id],
        })
    return units


@lru_cache(maxsize=None)
def isl_spot_youtube_ids () :
    """ 
    Returns {video hash: YouTube id} of the ISL-Spot videos, from the isl_spot_units table of ANNOTATIONS_DB.
    """
    con = open_db(ANNOTATIONS_DB)
    rows = con.execute('SELECT DISTINCT video_hash, youtube_id FROM isl_spot_units').fetchall()
    con.close()
    youtube_ids = dict(rows)
    assert len(youtube_ids) == len(rows), f'(isl_spot_youtube_ids): a video hash has more than one YouTube id in {ANNOTATIONS_DB}'
    return youtube_ids


@lru_cache(maxsize=None)
def isl_spot_video (video_hash) :
    """ Returns the path of the ISL-Spot news video with this hash: videos/isl_spot/<YouTube id>.mkv """
    youtube_ids = isl_spot_youtube_ids()
    assert video_hash in youtube_ids, f'(isl_spot_video): {video_hash!r} is not a video hash of isl_spot_units in {ANNOTATIONS_DB}'
    folder = dataset_path(ISL_SPOT_VIDEO_DIR)
    assert osp.isdir(folder), f'(isl_spot_video): {folder} is not a folder; the ISL-Spot videos are expected there'
    youtube_id = youtube_ids[video_hash]
    stems = {name: osp.splitext(name)[0] for name in os.listdir(folder)}
    names = sorted(name for name, stem in stems.items() if stem == youtube_id)
    assert len(names) == 1, f'(isl_spot_video): expected one file named {youtube_id}.* in {folder}, found {names}'
    return osp.join(folder, names[0])


def synonym_classes (db) :
    """
    The synonym classes of the dictionary signs as a list of hash lists, from the synonyms table of db.
        
    This list of list over hashes partitions them into equivalence classes.
    """
    con = open_db(db)
    rows = con.execute('SELECT synonym_class, hash FROM synonyms ORDER BY synonym_class, rowid').fetchall()
    con.close()
    classes = defaultdict(list)
    for synonym_class, sign_hash in rows :
        classes[synonym_class].append(sign_hash)
    return [classes[synonym_class] for synonym_class in sorted(classes)]


def isl_live_videos (db) :
    """
    Return a list of the form: 
       
       [(video_path, sign_hash, identity)] 

    for every row of the isl_live table of db, that is sorted. `identity` is either 'author1' | 'author2' 
    """
    con = open_db(db)
    rows = con.execute('SELECT video_path, hash, identity FROM isl_live').fetchall()
    con.close()
    return sorted(rows)


def corpus_store (db, rounds, sign_hashes) :
    """
    Returns a CorpusStore with one entry per hash of sign_hashes.
    """
    assert len(set(sign_hashes)) == len(sign_hashes), f'(corpus_store): sign_hashes repeats {len(sign_hashes) - len(set(sign_hashes))} hashes'
    assert len(rounds) > 0 and set(rounds) <= set(ALL_ROUNDS), f'(corpus_store): rounds must be a non-empty subset of {ALL_ROUNDS}, got {rounds!r}'
    con = open_db(db)
    dictionary_rows = con.execute('SELECT hash, title, source_clip_path FROM dictionary ORDER BY rowid').fetchall()
    clip_rows = con.execute('SELECT hash, phase, detected_clip_path, start_frame, end_frame FROM isl_5k ORDER BY rowid').fetchall()
    con.close()

    wanted = set(sign_hashes)
    first_rows = {}
    for sign_hash, title, source_clip_path in dictionary_rows :
        if sign_hash in wanted and sign_hash not in first_rows :
            first_rows[sign_hash] = (title, source_clip_path)
    absent = sorted(wanted - set(first_rows))
    assert not absent, f'(corpus_store): {len(absent)} hashes are not in the dictionary table of {db}, e.g. {absent[:3]}'

    entries = {}
    for sign_hash in sign_hashes :
        title, source_clip_path = first_rows[sign_hash]
        assert source_clip_path is not None, f'(corpus_store): sign {sign_hash} ({title}) has no dictionary clip in {db}'
        entries[sign_hash] = CorpusEntry(hash=sign_hash, title=title, source=dataset_path(source_clip_path))

    provenance = {}
    for sign_hash, phase, detected_clip_path, start_frame, end_frame in clip_rows :
        if sign_hash not in wanted or phase not in rounds :
            continue
        clip = dataset_path(detected_clip_path)
        record = ClipProvenance(video_hash=None, video_path=None, start_frame=start_frame, end_frame=end_frame, phase=f'phase{phase}')
        assert provenance.get(clip, record) == record, f'(corpus_store): {clip} has two different isl_5k rows, {provenance[clip]} and {record}'
        provenance[clip] = record
        entries[sign_hash].positives.append(clip)
    return CorpusStore.from_entries(entries, provenance=provenance)


@lru_cache(maxsize=None)
def class_vocab () :
    """
    Returns (hashes, titles) of the NUM_CLASSES classes of the released classifiers, from CLASSES_JSON
    """
    assert osp.isfile(CLASSES_JSON), f'(class_vocab): {CLASSES_JSON} is not a file; the class list ships with the checkpoints'
    with open(CLASSES_JSON, encoding='utf-8') as fp :
        classes = json.load(fp)
    hashes = [c['hash'] for c in classes]
    titles = [c['title'] for c in classes]
    assert len(hashes) == NUM_CLASSES, f'(class_vocab): {CLASSES_JSON} lists {len(hashes)} classes, expected {NUM_CLASSES}'
    assert hashes == sorted(set(hashes)), f'(class_vocab): the hashes of {CLASSES_JSON} are not sorted and unique'
    return hashes, titles


def sublocalization (json_path) :
    """
    Returns {clip path: {'n_frames', 'policy', 'start_frame', 'end_frame'}} for every ISL-5K clip, from json_path

    A record says which 16 frames of the clip hold the sign:

       policy 'explicit': the consecutive frames [start_frame, end_frame)
       policy 'linspace': 16 frames spread evenly over [start_frame, end_frame)

    n_frames is the number of frames in the clip.
    """
    assert osp.isfile(json_path), f'(sublocalization): {json_path} is not a file; the sublocalization file ships with the checkpoints'
    with open(json_path, encoding='utf-8') as fp :
        selections = json.load(fp)['selections']
    choices = {dataset_path(clip): record for clip, record in selections.items()}
    assert len(choices) == len(selections), f'(sublocalization): {len(selections)} keys of {json_path} name only {len(choices)} clips'
    without_policy = [clip for clip, record in choices.items() if 'policy' not in record]
    assert not without_policy, f'(sublocalization): {len(without_policy)} records of {json_path} have no policy, e.g. {without_policy[0]}'
    return choices


if __name__ == "__main__" :
    units = isl_spot_units(ANNOTATIONS_DB)
    marks = [token for unit in units for token in unit['tokens']]
    bound = [token for token in marks if token['sign_id']]
    print(f'(main): ISL-Spot: {len(units)} units, {len(marks)} marks, {len(bound)} bound to a dictionary sign')
    synonyms = synonym_classes(ANNOTATIONS_DB)
    sign_count = sum(len(members) for members in synonyms)
    print(f'(main): synonyms: {sign_count} signs in {len(synonyms)} classes')
    live = isl_live_videos(ANNOTATIONS_DB)
    print(f'(main): ISL-Live: {len(live)} videos')
    hashes, titles = class_vocab()
    store = corpus_store(ANNOTATIONS_DB, ALL_ROUNDS, hashes)
    positives = {clip for entry in store.entries.values() for clip in entry.positives}
    positives = sorted(positives)
    choices = sublocalization(SUBLOCALIZATION_JSON)
    without_choice = [clip for clip in positives if clip not in choices]
    print(f'(main): classes: {len(hashes)}, with {len(positives)} ISL-5K clips, {len(without_choice)} of them without a sublocalization record')

    video_hashes = sorted({unit['video_hash'] for unit in units})
    files = {
        'ISL-Spot videos': [isl_spot_video(video_hash) for video_hash in video_hashes],
        'DWPose files': [iu.hash_to_pose_path(video_hash) for video_hash in video_hashes],
        'dictionary clips': [entry.source for entry in store.entries.values()],
        'ISL-5K clips': positives,
        'ISL-Live videos': [dataset_path(video_path) for video_path, _, _ in live],
    }
    for name, paths in files.items() :
        missing = [path for path in paths if not osp.isfile(path)]
        example = f', e.g. {missing[0]}' if missing else ''
        print(f'(main): {name}: {len(paths)} files, {len(missing)} missing{example}')
