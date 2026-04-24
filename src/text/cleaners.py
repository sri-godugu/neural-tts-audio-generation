import re


def lowercase(text):
    return text.lower()


def collapse_whitespace(text):
    return re.sub(r'\s+', ' ', text).strip()


def expand_abbreviations(text):
    _abbrevs = [
        (r'\bmr\.', 'mister'), (r'\bmrs\.', 'misses'), (r'\bdr\.', 'doctor'),
        (r'\bst\.', 'saint'),  (r'\bco\.', 'company'), (r'\bjr\.', 'junior'),
        (r'\blt\.', 'lieutenant'), (r'\bgen\.', 'general'), (r'\bcapt\.', 'captain'),
        (r'\bsgt\.', 'sergeant'), (r'\bcol\.', 'colonel'), (r'\bft\.', 'fort'),
    ]
    for pattern, expansion in _abbrevs:
        text = re.sub(pattern, expansion, text, flags=re.IGNORECASE)
    return text


def expand_numbers(text):
    _ones = ['', 'one', 'two', 'three', 'four', 'five',
             'six', 'seven', 'eight', 'nine']
    def _replace(m):
        d = int(m.group())
        return _ones[d] if 0 < d < 10 else m.group()
    return re.sub(r'\b[1-9]\b', _replace, text)


def english_cleaners(text):
    text = lowercase(text)
    text = expand_abbreviations(text)
    text = expand_numbers(text)
    text = collapse_whitespace(text)
    return text
