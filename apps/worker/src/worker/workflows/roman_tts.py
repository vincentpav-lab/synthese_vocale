import base64
import json
import re
from datetime import timedelta

import mistralai.workflows as workflows
import pydantic
from mistralai.workflows import Depends
from mistralai.workflows.plugins.mistralai import get_mistral_client
from mistralai.workflows.plugins.mistralai.connectors import (
    ToolCallClient,
    connector,
    uses_connectors,
)

google_drive = connector("google_drive_mcp")

TTS_MODEL = "voxtral-mini-tts-3-0"
TTS_VOICE_ID = "voice_3137"
TTS_EXPRESSIVENESS = 2.6
TTS_RESPONSE_FORMAT = "mp3"
CHUNK_TARGET_WORDS = 400


class RomanTtsInput(pydantic.BaseModel):
    texte: str
    nom_fichier: str = "roman_audio.mp3"
    dossier_parent_id: str | None = None


class RomanTtsOutput(pydantic.BaseModel):
    nombre_mots: int
    nombre_morceaux: int
    taille_octets: int
    drive_file_id: str
    drive_view_url: str


def decouper_en_morceaux(texte: str, cible_mots: int = CHUNK_TARGET_WORDS) -> list[str]:
    texte = texte.strip()
    if not texte:
        return []
    morceaux: list[str] = []
    courant: list[str] = []
    courant_mots = 0
    for paragraphe in re.split(r"\n\s*\n", texte):
        paragraphe = paragraphe.strip()
        if not paragraphe:
            continue
        for phrase in re.split(r"(?<=[.!?…])\s+", paragraphe):
            phrase = phrase.strip()
            if not phrase:
                continue
            mots_phrase = phrase.split()
            if len(mots_phrase) > cible_mots:
                if courant:
                    morceaux.append(" ".join(courant))
                    courant = []
                    courant_mots = 0
                for i in range(0, len(mots_phrase), cible_mots):
                    morceaux.append(" ".join(mots_phrase[i : i + cible_mots]))
                continue
            if courant and courant_mots + len(mots_phrase) > cible_mots:
                morceaux.append(" ".join(courant))
                courant = [phrase]
                courant_mots = len(mots_phrase)
            else:
                courant.append(phrase)
                courant_mots += len(mots_phrase)
    if courant:
        morceaux.append(" ".join(courant))
    return morceaux


@workflows.activity(
    name="synthetiser-morceau",
    start_to_close_timeout=timedelta(minutes=5),
)
async def synthetiser_morceau(texte: str) -> str:
    client = get_mistral_client()
    response = await client.audio.speech.complete_async(
        model=TTS_MODEL,
        input=texte,
        voice_id=TTS_VOICE_ID,
        expressiveness=TTS_EXPRESSIVENESS,
        response_format=TTS_RESPONSE_FORMAT,
    )
    return response.audio_data


@workflows.activity(name="fusionner-morceaux-audio")
async def fusionner_morceaux_audio(morceaux_b64: list[str]) -> str:
    fusionnes = b"".join(base64.b64decode(morceau) for morceau in morceaux_b64)
    return base64.b64encode(fusionnes).decode()


@workflows.activity(
    name="deposer-fichier-drive",
    start_to_close_timeout=timedelta(minutes=10),
)
async def deposer_fichier_drive(
    titre: str,
    contenu_b64: str,
    dossier_parent_id: str | None,
    client: ToolCallClient = Depends(google_drive),
) -> dict:
    arguments: dict = {
        "title": titre,
        "base64_content": contenu_b64,
        "content_mime_type": "audio/mpeg",
        "disable_conversion_to_google_type": True,
    }
    if dossier_parent_id:
        arguments["parent_id"] = dossier_parent_id
    result = await client.call_tool(tool_name="create_file", arguments=arguments)
    payload = json.loads(result["content"][0]["text"])
    return {"id": payload["id"], "view_url": payload.get("view_url") or ""}


@workflows.workflow.define(name="roman-tts", on_behalf_of=True)
@uses_connectors(google_drive)
class RomanTtsWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, entree: RomanTtsInput) -> RomanTtsOutput:
        morceaux = decouper_en_morceaux(entree.texte)
        if not morceaux:
            raise workflows.WorkflowError("Le texte fourni est vide.")
        audios_b64: list[str] = []
        for morceau in morceaux:
            audios_b64.append(await synthetiser_morceau(morceau))
        audio_fusionne_b64 = await fusionner_morceaux_audio(audios_b64)
        depot = await deposer_fichier_drive(
            entree.nom_fichier, audio_fusionne_b64, entree.dossier_parent_id
        )
        return RomanTtsOutput(
            nombre_mots=len(entree.texte.split()),
            nombre_morceaux=len(morceaux),
            taille_octets=len(base64.b64decode(audio_fusionne_b64)),
            drive_file_id=depot["id"],
            drive_view_url=depot["view_url"],
        )
