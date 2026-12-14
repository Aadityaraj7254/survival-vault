
from vault.language import (
    has_non_english_language_suffix,
    is_english_article,
)


def test_detects_language_suffix():
    assert has_non_english_language_suffix("CT_head/tr")
    assert has_non_english_language_suffix("Atlantic_Health/id")


def test_english_path_is_not_rejected_by_suffix():
    assert not has_non_english_language_suffix("Cocaine")


def test_english_article_is_kept():
    text = (
        "The patient presents with chest pain and shortness of breath. "
        "Assess the airway, breathing, and circulation. Obtain vital signs "
        "and evaluate the patient for potentially life-threatening causes. "
    ) * 4

    assert is_english_article("Chest_pain", text)


def test_indonesian_article_is_rejected_by_path():
    text = "Informasi mengenai rumah sakit dan pelayanan kesehatan."
    assert not is_english_article("Atlantic_Health/id", text)


def test_french_article_is_rejected_by_text():
    text = (
        "Ce guide explique comment réparer un appareil et remplacer "
        "les composants endommagés. Débranchez toujours l'appareil "
        "avant de commencer la réparation. Utilisez les outils adaptés "
        "et suivez les instructions de sécurité."
    ) * 4

    assert not is_english_article("Info/Third-party_payment_services", text)
