# Kobling til ModelRig

LanguageRig og [ModelRig](https://github.com/Ternedal/ModelRig) har separate
installationer. ModelRig skal ikke importere LanguageRig som Python-afhængighed.
LanguageRig forbereder data og modeller; ModelRig bruger den lokale Ollama og
sit eksisterende RAG-index til chat og dokumentopslag.

| Forløb | LanguageRig | Eksisterende grænseflade |
| --- | --- | --- |
| Trænet model | Merge, operatørkonverteret GGUF og lokal registrering | Ollama create og /api/tags; ModelRigs modelvælger |
| Bogopslag | Kapitel-/sidebaseret eksport og publish-rag | POST /api/v1/rag/ingest med documents, chunk_size og overlap |
| Direkte modelsammenligning | Baseline/kandidat, modeldigests og HTML | Lokal Ollama /api/tags og /api/chat |

## Samme Ollama-instans

Brug samme adresse som ModelRigs MODELRIG_OLLAMA_URL. CLI'en læser denne
miljøvariabel som standard for registrering og sammenligning; ellers bruges
http://127.0.0.1:11434. På en rig, der bruger port 11435, sættes adressen sådan:

~~~powershell
$env:MODELRIG_OLLAMA_URL = "http://127.0.0.1:11435"
~~~

~~~bash
export MODELRIG_OLLAMA_URL=http://127.0.0.1:11435
~~~

Ved brug fra WSL skal den valgte lokale Ollama-adresse kunne nås fra WSL.
register-model og evaluate accepterer kun loopback (localhost eller en
loopback-IP som 127.0.0.1), og register-model kalder Ollama-CLI'en
(ollama create), som derfor skal være på PATH i samme miljø.
En vellykket registrering gør kandidatnavnet tilgængeligt via Ollamas modeloversigt.
ModelRig skifter ikke standardmodel automatisk. Se [README](../README.md) for
merge, GGUF-konvertering, pakning og registrering.

## Bogopslag

Hvert document indeholder text og et stabilt source-ID. Alle tekststykker fra
samme kapitel/side sendes samlet, så genudsendelse kan erstatte den eksisterende
kilde. Publish bruger et eksisterende parret enhedstoken fra
MODELRIG_DEVICE_TOKEN; LanguageRig foretager ingen ny parring og gemmer ikke
tokenet i eksport eller kvittering.

ModelRig-serverens baseadresse gives eksplicit til publish-rag, hvis den
afviger fra http://127.0.0.1:8080. Eksporten og API-kontrakten er testet mod
en lokal HTTP-fixture. Den rigtige rig skal stadig afprøves.

## Status og evaluering

Trained betyder, at træningskørslen er afsluttet. Registered betyder, at
Ollama har registreret kandidaten. En afsluttet comparison betyder, at
de forventede modelsvar er modtaget og gemt. Disse tilstande dokumenterer
ikke i sig selv bedre dansk, faglig korrekthed eller fungerende værktøjskald.

### Versioneret dansk evalueringssæt og regressionsgate

`evals/danish-core-v1.jsonl` er 37 cases: 35 med én deterministisk kontrol og 2
fritekst-cases til menneskelig vurdering. Kontrollerne dækker instruktion,
retskrivning, bøjning (flertal, bestemt form, køn, datid, gradbøjning),
talord (halvtreds/halvfjerds/halvfems), datoer, tekstgrundlag, inklusive "ved
ikke" når teksten ikke svarer, samt format. `evals/danish-core-v1.manifest.json`
binder filens sha256 og tærsklerne. Ændres en case eller en tærskel, er det en
ny version.

~~~powershell
& .\.venv\Scripts\languagerig.exe evaluate evals\danish-core-v1.jsonl .\data\eval\run1 --baseline <baseline> --candidate <kandidat>
& .\.venv\Scripts\languagerig.exe gate evals\danish-core-v1.manifest.json .\data\eval\run1\comparison.json
~~~

`gate` giver `PASS`, `FAIL` (med hver regredieret case navngivet) eller
`NOT_COMPARABLE`: andre case-bytes, en case der mangler, er dobbelt eller har
skiftet kategori, eller en ufuldstændig eller fejlformet kørsel. Exit-koderne er
0 for PASS, 1 for FAIL, 3 for NOT_COMPARABLE og 2 for ulæseligt input. Gaten
genberegner hver kontrol ud fra de gemte svar med sættets egne definitioner og
stoler aldrig på kørslens egne resultater. `one_of` bruges til sproglig
korrekthed og tåler NFC, store og små bogstaver, mellemrum og ét afsluttende
punktum eller udråbstegn. Formatkrav, som "Svar kun med tallet" og datoformater, kontrolleres med `exact`. `exact` ser kun bort fra mellemrum og linjeskift før og efter svaret. Gaten afviser også en kørsel med tomme modelnavne, manglende eller ens digests, tomme svar eller prompts, der afviger fra sættet. `json_keys`
afviser dublerede nøgler og NaN/Infinity. Tærsklerne er **ikke kalibreret**: v1 kræver kun, at ingen kontrol,
baseline består, fejler på kandidaten. En absolut bundgrænse sættes først, når
en baseline er målt på riggen. Gaten dømmer kun de automatiske kontroller og
påstår aldrig bedre dansk.

### Kvalitetshistorik over tid

Hver gate-dom kan føres ind i en lokal, kun-tilføj-historik, så kvaliteten af
successive modelversioner på samme fastlåste sæt kan læses som en serie:

~~~powershell
& .\.venv\Scripts\languagerig.exe history record evals\danish-core-v1.manifest.json .\data\eval\run1\comparison.json
& .\.venv\Scripts\languagerig.exe history show
~~~

`record` tager aldrig en dom som input: den genberegner dommen med gaten ud fra
comparison-filen og manifestet og føjer den til `data\eval\quality-history.jsonl`.
Det gælder også `FAIL` og `NOT_COMPARABLE`. Gaten læser hver inputfil én gang, så
dommen og de gemte SHA-256-værdier for manifest og comparison stammer fra de samme
bytes. Exit 0 betyder, at dommen er ført ind; selve dommen står i posten. Samme
comparison på samme manifest føres kun ind én gang. Hver linje har `seq` og
`prev_sha256` (SHA-256 af forrige linjes bytes) og skal følge postens skema
(felter og typer), og tallene i en post skal passe sammen, sådan som gaten laver
dem (kategorier summer til totaler, pass rate = beståede/total, FAIL har grunde). En
dømt post (`PASS`/`FAIL`) skal også følge gatens regler for modellerne: to forskellige
modelnavne, der ikke er blanke, og præcis én digest for hver af dem, der ikke er
blank, og som ikke er ens (ens digest er samme model to gange, som gaten kalder
`NOT_COMPARABLE`). Historikfiler skrevet før X-V02d (#16), hvor `model_digests` kunne
rumme flere end de to dømte modeller, afvises derfor. På `main` var det kun muligt den
19.12.2026 mellem #13 (kl. 09.01) og #16 (kl. 16.04), og der er aldrig ført historik på
riggen. En ældre checkout eller branch fra før #16 kan stadig skrive det gamle format;
dens historik kan ikke læses af den nuværende version. Både `record` og `show` verificerer hele historikken mod kæden
og skemaet først; en historik, der fejler, afvises med exit 2, og `record` skriver
så intet. Kun én skriver ad gangen (OS-lås på filen). Ud over historikfilen
opretter `record` kun dens mappe.

Hvad verifikationen viser, og hvad den ikke viser:

1. En ændring af en post, der efterfølges af en anden post (redigering, indsættelse,
   fjernelse, omordning), bryder kæden og afvises.
2. En ændring af den **sidste** post afvises kun, hvis den bryder skemaet eller
   skærer linjen over. En skemagyldig ændring (fx dommen fra FAIL til PASS med
   grundene tømt)
   passerer, fordi ingen senere post binder dens hash. Det ses kun ved at
   sammenligne `tip_sha256` med en værdi gemt andetsteds.
3. Fjernelse af en eller flere hele poster i slutningen, eller en tømt fil,
   passerer: et gyldigt forstykke er selv gyldigt. Det ses kun ved at sammenligne
   `entries` og `tip_sha256` med værdier gemt andetsteds.
4. En konsistent omskrivning af hele historikken passerer. Kæden er ikke en
   signatur og beskytter ikke mod en, der har skriveadgang.

`show` tager ingen lås: mens en anden proces skriver, kan den fejle (Windows) eller
se en halv linje (POSIX); begge meldes som fejl, og et nyt forsøg bagefter lykkes.
Historikken påstår ikke bedre dansk ud over gatens automatiske kontroller.

GPU-træning, GGUF-konvertering, modelkvalitet og klientadfærd afprøves på
riggen. Den direkte sammenligning bruger ikke ModelRigs RAG; en separat
RAG-måling skal give baseline og kandidat samme dokumentadgang.

## Flytning og kilde

Piloten er flyttet fra ModelRig-kladden
[PR #2091](https://github.com/Ternedal/ModelRig/pull/2091),
kildecommit ef38c200b7372b4046627d8a313bcb2d699f07da.
Python-koden, tests og modelkonfigurationen er bevaret fra denne commit;
installationsstier, CI og dokumentationslinks er tilpasset det selvstændige repo.
Den oprindelige MIT-licens er bevaret.
