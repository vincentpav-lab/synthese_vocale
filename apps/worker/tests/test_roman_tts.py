from worker.workflows.roman_tts import CHUNK_TARGET_WORDS, decouper_en_morceaux


def test_texte_vide_retourne_liste_vide():
    assert decouper_en_morceaux("   \n  ") == []


def test_petit_texte_un_seul_morceau():
    texte = "Bonjour le monde. Ceci est un test."
    morceaux = decouper_en_morceaux(texte, cible_mots=400)
    assert morceaux == [texte]


def test_decoupage_respecte_la_cible_et_les_phrases():
    phrase = "mot " * 50
    texte = "\n\n".join([phrase.strip() + "."] * 20)
    morceaux = decouper_en_morceaux(texte, cible_mots=CHUNK_TARGET_WORDS)
    assert len(morceaux) > 1
    for morceau in morceaux:
        assert len(morceau.split()) <= CHUNK_TARGET_WORDS
    assert sum(len(m.split()) for m in morceaux) == 20 * 50


def test_phrase_trop_longue_coupee_par_mots():
    texte = " ".join(["mot"] * (CHUNK_TARGET_WORDS + 10))
    morceaux = decouper_en_morceaux(texte, cible_mots=CHUNK_TARGET_WORDS)
    assert [len(m.split()) for m in morceaux] == [CHUNK_TARGET_WORDS, 10]


def test_aucun_mot_perdu_ni_coupe():
    texte = (
        "Premier paragraphe avec plusieurs phrases. Voici une autre phrase ! "
        "Et une question ?\n\nSecond paragraphe, plus long, avec encore des phrases. "
        "Dernière phrase ici."
    )
    morceaux = decouper_en_morceaux(texte, cible_mots=10)
    reconstruit = " ".join(morceaux).split()
    assert reconstruit == texte.split()
