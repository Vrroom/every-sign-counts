"""Hash-keyed store of annotated sign clips merged across mining phases."""
import os.path as osp
from collections import defaultdict
from dataclasses import dataclass, field

# Clip file names repeat across sign folders (many clips are named detected_000_000.mp4),
# so every path key must be the normalized absolute path.
def normalize_clip_path(path):
    assert path is not None, '(normalize_clip_path): path is required'
    return osp.normpath(osp.abspath(str(path)))


@dataclass
class CorpusEntry:
    hash: str
    title: str
    source: str
    positives: list = field(default_factory=list)
    negatives: list = field(default_factory=list)
    aliases: list = field(default_factory=list)


@dataclass(frozen=True)
class ClipProvenance:
    video_hash: str
    video_path: str
    start_frame: int
    end_frame: int
    phase: str


class CorpusStore:

    @classmethod
    def from_entries(cls, entries, provenance=None):
        store = cls.__new__(cls)
        store.phases = ()
        store.driver_file = None
        store.entries = dict(entries)
        store.dropped_clips = 0
        store.merge_counts = {}
        store.provenance = dict(provenance or {})
        store.build_title_index()
        return store

    def build_title_index(self):
        self.title_index = defaultdict(list)
        for h, e in self.entries.items():
            self.title_index[e.title.strip().lower()].append(h)

    def phase_of(self, clip_path):
        """ Returns the round of an ISL-5K clip as 'phase<N>', or None for any other clip """
        p = self.provenance.get(normalize_clip_path(clip_path))
        return p.phase if p is not None else None
