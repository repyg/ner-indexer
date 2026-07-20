from collections import defaultdict
from natasha import Segmenter, NewsEmbedding, NewsNERTagger
from config import STOP_WORDS

def init_natasha():
    """Инициализация нейросетевых моделей Natasha"""
    segmenter = Segmenter()
    emb = NewsEmbedding()
    ner_tagger = NewsNERTagger(emb)
    return segmenter, ner_tagger

def is_stop_word(text):
    t = text.lower()
    if t in STOP_WORDS:
        return True
    for sw in STOP_WORDS:
        if t.startswith(sw) and (len(t) - len(sw) <= 2):
            return True
    return False

def clean_entity(text):
    text = text.strip(".,;:!?\"'()«» \t\n")
    parts = text.split()
    cleaned = []
    for p in parts:
        if '-' in p:
            sub_parts = p.split('-')
            cleaned.append('-'.join([s.capitalize() for s in sub_parts]))
        else:
            cleaned.append(p.capitalize())
    return " ".join(cleaned)

def is_same_entity(name1, name2):
    if abs(len(name1) - len(name2)) > 3:
        return False
    parts1 = name1.split()
    parts2 = name2.split()
    if len(parts1) != len(parts2):
        return False
    for p1, p2 in zip(parts1, parts2):
        min_len = min(len(p1), len(p2))
        common = 0
        for i in range(min_len):
            if p1[i] == p2[i]:
                common += 1
            else:
                break
        diff1 = len(p1) - common
        diff2 = len(p2) - common
        if diff1 > 2 or diff2 > 2:
            return False
        if common < 3 and (diff1 > 0 or diff2 > 0):
            return False
    return True

def merge_entities_with_indices(raw_dict):
    """Склеивает похожие сущности и объединяет списки их абзацев"""
    merged = defaultdict(list)
    canonical_names = []
    
    sorted_raw = sorted(raw_dict.items(), key=lambda x: len(x[1]), reverse=True)
    
    for name, indices in sorted_raw:
        match = None
        for canonical in canonical_names:
            if is_same_entity(canonical, name):
                match = canonical
                break
        
        if match:
            merged[match].extend(indices)
        else:
            canonical_names.append(name)
            merged[name].extend(indices)
            
    for name in merged:
        merged[name] = sorted(list(set(merged[name])))
        
    return merged