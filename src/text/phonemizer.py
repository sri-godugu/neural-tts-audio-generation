from .symbols import symbol_to_id, id_to_symbol, NUM_SYMBOLS
from .cleaners import english_cleaners


def text_to_sequence(text, use_phonemes=False):
    """
    Convert a text string to a list of integer symbol IDs.
    If use_phonemes=True and the 'phonemizer' package is installed,
    the text is first converted to ARPABET via espeak before mapping.
    """
    text = english_cleaners(text)

    if use_phonemes:
        try:
            from phonemizer import phonemize
            text = phonemize(
                text, backend='espeak', language='en-us',
                with_stress=True, njobs=1,
            )
        except ImportError:
            pass   # fall back to character-level

    return [symbol_to_id.get(c, 0) for c in text]


def sequence_to_text(sequence):
    return ''.join(id_to_symbol.get(i, '?') for i in sequence)
