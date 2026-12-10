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
    fichier_texte_id: str | None = None
    titre_fichier_texte: str | None = None
    nom_fichier: str = "roman_audio.mp3"
    deposer_sur_drive: bool = False
    dossier_parent_id: str | None = None
    expiration_lien_heures: int = 24


class RomanTtsOutput(pydantic.BaseModel):
    nombre_mots: int
    nombre_morceaux: int
    taille_octets: int
    fichier_id: str
    url_telechargement: str
    drive_file_id: str = ""
    drive_view_url: str = ""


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
    name="resoudre-fichier-par-titre",
)
async def resoudre_fichier_par_titre(
    titre: str,
    client: ToolCallClient = Depends(google_drive),
) -> str:
    result = await client.call_tool(
        tool_name="search_files",
        arguments={
            "query": f"title = '{titre.replace(chr(39), chr(92) + chr(39))}' and (mimeType = 'text/markdown' or mimeType = 'text/plain' or mimeType = 'application/vnd.google-apps.document')",
            "page_size": 5,
        },
    )
    payload = json.loads(result["content"][0]["text"])
    files = payload.get("files") or []
    if not files:
        raise workflows.WorkflowError(
            f"Aucun fichier .md, .txt ou Google Doc trouvé avec le titre '{titre}'."
        )
    return files[0]["id"]


@workflows.activity(
    name="lire-texte-depuis-drive",
    start_to_close_timeout=timedelta(minutes=5),
)
async def lire_texte_depuis_drive(
    fichier_id: str,
    client: ToolCallClient = Depends(google_drive),
) -> str:
    result = await client.call_tool(
        tool_name="read_file_content", arguments={"file_id": fichier_id}
    )
    payload = json.loads(result["content"][0]["text"])
    return payload["file_content"]


@workflows.activity(
    name="synthetiser-morceau",
    start_to_close_timeout=timedelta(minutes=5),
)
async def synthetiser_morceau(index: int, texte: str) -> str:
    client = get_mistral_client()
    response = await client.audio.speech.complete_async(
        model=TTS_MODEL,
        input=texte,
        voice_id=TTS_VOICE_ID,
        expressiveness=TTS_EXPRESSIVENESS,
        response_format=TTS_RESPONSE_FORMAT,
    )
    audio = base64.b64decode(response.audio_data)
    fichier = await client.files.upload_async(
        file={"file_name": f"roman_tts_chunk_{index}.mp3", "content": audio},
        purpose="agentic_safety",
    )
    return fichier.id


@workflows.activity(
    name="fusionner-morceaux-audio",
    start_to_close_timeout=timedelta(minutes=10),
)
async def fusionner_morceaux_audio(morceaux_file_ids: list[str]) -> dict:
    client = get_mistral_client()
    fusionnes = b""
    for file_id in morceaux_file_ids:
        reponse = await client.files.download_async(file_id=file_id)
        await reponse.aread()
        fusionnes += reponse.content
    fichier = await client.files.upload_async(
        file={"file_name": "roman_tts_fusionne.mp3", "content": fusionnes},
        purpose="agentic_safety",
    )
    return {"file_id": fichier.id, "taille_octets": len(fusionnes)}


@workflows.activity(
    name="creer-lien-telechargement",
    start_to_close_timeout=timedelta(minutes=2),
)
async def creer_lien_telechargement(audio_file_id: str, expiration_heures: int) -> str:
    client = get_mistral_client()
    reponse = await client.files.get_signed_url_async(
        file_id=audio_file_id, expiry=min(max(expiration_heures, 1), 168)
    )
    return reponse.url


@workflows.activity(
    name="deposer-fichier-drive",
    start_to_close_timeout=timedelta(minutes=10),
)
async def deposer_fichier_drive(
    titre: str,
    audio_file_id: str,
    dossier_parent_id: str | None,
    client: ToolCallClient = Depends(google_drive),
) -> dict:
    mistral = get_mistral_client()
    reponse = await mistral.files.download_async(file_id=audio_file_id)
    await reponse.aread()
    contenu_b64 = base64.b64encode(reponse.content).decode()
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
        if (entree.fichier_texte_id is None) == (entree.titre_fichier_texte is None):
            raise workflows.WorkflowError(
                "Indiquez exactement un des deux champs : fichier_texte_id ou titre_fichier_texte."
            )
        fichier_id = entree.fichier_texte_id or await resoudre_fichier_par_titre(
            entree.titre_fichier_texte or ""
        )
        texte = await lire_texte_depuis_drive(fichier_id)
        morceaux = decouper_en_morceaux(texte)
        if not morceaux:
            raise workflows.WorkflowError("Le fichier texte fourni est vide.")
        morceaux_file_ids: list[str] = []
        for index, morceau in enumerate(morceaux):
            morceaux_file_ids.append(await synthetiser_morceau(index, morceau))
        fusion = await fusionner_morceaux_audio(morceaux_file_ids)
        url = await creer_lien_telechargement(
            fusion["file_id"], entree.expiration_lien_heures
        )
        drive_file_id = ""
        drive_view_url = ""
        if entree.deposer_sur_drive:
            depot = await deposer_fichier_drive(
                entree.nom_fichier, fusion["file_id"], entree.dossier_parent_id
            )
            drive_file_id = depot["id"]
            drive_view_url = depot["view_url"]
        return RomanTtsOutput(
            nombre_mots=len(texte.split()),
            nombre_morceaux=len(morceaux),
            taille_octets=fusion["taille_octets"],
            fichier_id=fusion["file_id"],
            url_telechargement=url,
            drive_file_id=drive_file_id,
            drive_view_url=drive_view_url,
        )
