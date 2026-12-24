"""English Tokenizer, Stopword Filter & Canonical Porter Stemmer (1980) for Cranfield Benchmark.

Provides two cleanly separated term-selection modes for Cranfield (Mục 2 & Mục 5):
  - Mode 1 (Raw): lowercased alphabetic/numeric tokens only (no stemming, minimal filtering).
  - Mode 2 (Porter + Stopwords + Luhn Resolution Power): full canonical IR term selection.
"""

from __future__ import annotations

import re
from typing import List, Set


ENGLISH_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves", "also", "may", "must", "shall", "one",
    "two", "three", "using", "used", "use", "given", "obtained", "found", "shown",
}

_EN_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


class PorterStemmer:
    """Faithful pure-Python implementation of the canonical Martin Porter (1980) Stemmer."""

    def _cons(self, word: str, i: int) -> bool:
        ch = word[i]
        if ch in "aeiou":
            return False
        if ch == "y":
            return True if i == 0 else not self._cons(word, i - 1)
        return True

    def _m(self, word: str) -> int:
        n = 0
        i = 0
        length = len(word)
        while i < length and self._cons(word, i):
            i += 1
        while i < length:
            while i < length and not self._cons(word, i):
                i += 1
            if i >= length:
                break
            while i < length and self._cons(word, i):
                i += 1
            n += 1
        return n

    def _has_vowel(self, word: str) -> bool:
        return any(not self._cons(word, i) for i in range(len(word)))

    def _double_c(self, word: str) -> bool:
        return len(word) >= 2 and word[-1] == word[-2] and self._cons(word, len(word) - 1)

    def _cvc(self, word: str) -> bool:
        if len(word) < 3:
            return False
        return (
            self._cons(word, len(word) - 1)
            and not self._cons(word, len(word) - 2)
            and self._cons(word, len(word) - 3)
            and word[-1] not in "wxy"
        )

    def stem(self, word: str) -> str:
        if len(word) <= 2 or not word.isalpha():
            return word
        w = word.lower()

        # Step 1a
        if w.endswith("sses"):
            w = w[:-2]
        elif w.endswith("ies"):
            w = w[:-2]
        elif not w.endswith("ss") and w.endswith("s"):
            w = w[:-1]

        # Step 1b
        step1b_extra = False
        if w.endswith("eed"):
            if self._m(w[:-3]) > 0:
                w = w[:-1]
        elif w.endswith("ed") and self._has_vowel(w[:-2]):
            w = w[:-2]
            step1b_extra = True
        elif w.endswith("ing") and self._has_vowel(w[:-3]):
            w = w[:-3]
            step1b_extra = True

        if step1b_extra:
            if w.endswith(("at", "bl", "iz")):
                w += "e"
            elif self._double_c(w) and w[-1] not in "lsz":
                w = w[:-1]
            elif self._m(w) == 1 and self._cvc(w):
                w += "e"

        # Step 1c
        if w.endswith("y") and self._has_vowel(w[:-1]):
            w = w[:-1] + "i"

        # Step 2
        step2_rules = (
            ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
            ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"),
            ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
            ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"),
            ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
        )
        for suf, rep in step2_rules:
            if w.endswith(suf):
                stem_part = w[: -len(suf)]
                if self._m(stem_part) > 0:
                    w = stem_part + rep
                break

        # Step 3
        step3_rules = (
            ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"),
            ("ical", "ic"), ("ful", ""), ("ness", ""),
        )
        for suf, rep in step3_rules:
            if w.endswith(suf):
                stem_part = w[: -len(suf)]
                if self._m(stem_part) > 0:
                    w = stem_part + rep
                break

        # Step 4
        step4_sufs = (
            "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement",
            "ment", "ent", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
        )
        matched4 = False
        for suf in step4_sufs:
            if w.endswith(suf):
                stem_part = w[: -len(suf)]
                if self._m(stem_part) > 1:
                    w = stem_part
                matched4 = True
                break
        if not matched4 and w.endswith("ion"):
            stem_part = w[:-3]
            if stem_part and stem_part[-1] in "st" and self._m(stem_part) > 1:
                w = stem_part

        # Step 5a & 5b
        if w.endswith("e"):
            stem_part = w[:-1]
            m_val = self._m(stem_part)
            if m_val > 1 or (m_val == 1 and not self._cvc(stem_part)):
                w = stem_part
        if self._m(w) > 1 and self._double_c(w) and w.endswith("l"):
            w = w[:-1]

        return w


class EnglishTokenizer:
    """English tokenizer compatible with QueryProcessor and TermSelector for Cranfield."""

    def __init__(
        self,
        use_stemming: bool = True,
        remove_stopwords: bool = True,
    ) -> None:
        self.use_stemming = use_stemming
        self.remove_stopwords = remove_stopwords
        self.stopwords: Set[str] = set(ENGLISH_STOPWORDS)
        self._stemmer = PorterStemmer()
        self._cache: dict[str, str] = {}

    def _stem_cached(self, tok: str) -> str:
        res = self._cache.get(tok)
        if res is None:
            res = self._stemmer.stem(tok)
            self._cache[tok] = res
        return res

    def tokenize(self, text: str, remove_stopwords: bool | None = None) -> List[str]:
        if not text:
            return []
        do_rm = self.remove_stopwords if remove_stopwords is None else remove_stopwords
        out: List[str] = []
        sw = self.stopwords
        for m in _EN_TOKEN_RE.finditer(text.lower()):
            tok = m.group(0)
            if len(tok) <= 1 and not tok.isdigit():
                continue
            if do_rm and tok in sw:
                continue
            if self.use_stemming:
                tok = self._stem_cached(tok)
            out.append(tok)
        return out
