
from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 0

LANGUAGE_SUFFIXES = {
    "ar", "de", "es", "fr", "id", "it", "ja",
    "ko", "nl", "pl", "pt", "ru", "tr", "zh",
}


def has_non_english_language_suffix(path: str) -> bool:
    """Return True when the final path segment is a known language code."""
    final_segment = path.rstrip("/").rsplit("/", 1)[-1].lower()
    return final_segment in LANGUAGE_SUFFIXES


def is_english_article(path: str, text: str) -> bool:
    """Conservatively identify likely English articles."""
    if has_non_english_language_suffix(path):
        return False

    cleaned = text.strip()

    if len(cleaned) < 100:
        # Short text is difficult to classify reliably.
        return True

    try:
        predictions = detect_langs(cleaned[:5000])
    except LangDetectException:
        # Preserve uncertain content for review.
        return True

    if not predictions:
        return True

    best = predictions[0]

    if best.prob >= 0.85:
        return best.lang == "en"

    # Don't discard an article when the result is uncertain.
    return True
