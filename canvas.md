# Canvas di Progetto — CreatorID

**Gruppo:** CreatorID (Gruppo Hackathon)
**Componenti:** Amerigo Di Maria, Rubak Kannankara, Alessio Alaimo
**Corso:** Deep Learning, Unsupervised Learning e AI Generativa — ITS Digital Academy a.a. 2026/2027

---

- **Il problema, in una frase:**
  Quando un content creator genera immagini con modelli AI (Midjourney, Flux, VeniceAI, Stable Diffusion) per serie, thumbnail o merch, il soggetto subisce spesso *identity drift* (cambia tratti, accessori o diventa irriconoscibile) e oggi il controllo qualità è manuale e soggettivo.

- **Chi lo userebbe:**
  Content creator digitali, social media manager, art director e piccoli studi creativi che gestiscono virtual influencer, mascotte, personaggi ricorrenti o linee di prodotti brandizzati in pipeline generative.

- **Input (cosa entra, da dove):**
  - **Modalità 1-vs-N (Catalogo):** un'immagine AI generata (PNG, JPG, WEBP, BMP; caricata live via Drag & Drop, file picker, incollata da clipboard `⌘V/Ctrl+V`, oppure passata da CLI `predici.py`) + opzionalmente 1–9 immagini di riferimento caricate in diretta per registrare un nuovo soggetto nel catalogo.
  - **Modalità 1-vs-1 (Confronto Diretto):** una coppia qualsiasi di immagini caricate in diretta (*Immagine A di Riferimento* vs *Immagine B Generata*).

- **Output (cosa esce, in che forma):**
  - **CLI ufficiale (`predici(percorso, soglia=None) -> str`):** restituisce il nome del soggetto identificato nel catalogo oppure `"sconosciuto"` se la similarità cosenica cade sotto la soglia automatica di pipeline (`0.44` su volti Face Identity con Gate ArcFace ≥ `0.38` / `0.62` su Object/Mascot).
  - **Web App FastAPI (`predici_dettagliato` / `compara_coppia`):**
    1. Verdetto di identificazione + **Similarità del Coseno** (0–100%) con slider soglia interattivo live e guardrail anti-soglia errata;
    2. Confronto in tempo reale fra i 5 spazi di feature della pipeline attiva (*ArcFace 512-D, Face-DINOv2, MediaPipe 478 Tratti, CLIP Full-Frame* per i volti; *Baseline HSV+HOG, ResNet-50, DINOv2-small, CLIP ViT-B/32, Fusion* per oggetti/mascotte) e classifica completa sul catalogo;
    3. **Spiegabilità Visiva:** *Tratti del Viso & Segni Distintivi* (MediaPipe 478-Mesh, stima posa/profilo, iride, sottotono CIELAB, colore capelli *hairline*, micro-segni DoG, 4 regioni anatomiche Face-Crop DINOv2 + ritaglio viso 2-Stage da figure intere) e *Patch Cosine Similarity Heatmap* (16×16 DINOv2);
    4. **Unsupervised Learning:** proiezione **PCA 2D** live dedicata allo spazio volti e allo spazio oggetti + punteggio di anomalia **Isolation Forest / Z-score**.

- **L'ambito (cosa il sistema sa fare e cosa no):**
  - **Cosa sa fare:** instradamento automatico **Dual-Pipeline con Modality Isolation** 100% locale e offline: (1) su **personaggi/virtual influencer AI con volto** attiva la pipeline **Face Identity** con **ritaglio esplicito del viso a 2 stadi** (*Stage-1 multi-scale + zoom fascia alta 58% → Stage-2 crop `2.15×` a `512×512` + ri-allineamento 5-punti SCRFD/MediaPipe + Pose-Mirror ArcFace 512-D 92% + Low-Light CLAHE + MediaPipe 478 & Hairline CIELAB 29-D 8% + Hard ArcFace Gate ≥38% + Pose-Aware Profile & Margin Recovery* + Face-Crop DINOv2 4-zone + Mean-Centering + Top-2), azzerando i falsi positivi sulle figure intere e recuperando profili laterali, controluce, occlusioni parziali e scatti notturni; (2) su **mascotte 3D, prodotti e merch** attiva la pipeline **Object/Mascot** (*DINOv2 55% + CLIP 45%*) strettamente isolata dai soggetti ritratto, rigettando OOD/glitch/prompt-injection.
  - **Cosa NON sa fare:** i ritratti nel catalogo sono **personaggi virtuali sintetici 100% generati da AI (nessuna persona reale)**, in pieno rispetto della Regola 7 del dossier; non è progettato per sorveglianza o biometria su persone reali senza consenso; non separa più soggetti affiancati con uguale peso; degrada su blur estremo (`r≥14`), occlusioni >60%, ritagli marginali (<15% area), volti nativi <72 px in figure intere lontanissime, o coppie 1-vs-1 di due primi piani studio generati con identico prior geometrico (*AI Same-Face*) senza contesto di catalogo.

- **La tecnica del corso e perché:**
  Pipeline integrata **100% locale** sui **3 blocchi del corso + "tecnologia mai vista"**:
  1. **Deep Learning (Lab 1–11):** *frozen embeddings* L2-normalizzati con routing automatico: **InsightFace SCRFD + ArcFace 512-D (`w600k_r50`)** con ritaglio 2-Stage, *Pose-Mirror* (`max(orig, 0.96·flip)`), *Low-Light CLAHE* e **Aligned Face-Crop DINOv2** sui ritratti; **DINOv2-small + CLIP ViT-B/32** (896-D) su oggetti/mascotte, con matching ibrido Centroide + Top-2 e spiegabilità **Patch Cosine Heatmap (16×16)**.
  2. **Unsupervised Learning (Lab 12–16):** **PCA 2D** dedicata allo spazio volti e allo spazio oggetti, **Mean-Centering** per rimuovere il modo comune tra volti simili, **K-Means + Silhouette cosenica + ARI** e **Isolation Forest + Z-score** per anomaly detection.
  3. **AI Generativa & Tecnologia Mai Vista (Lab 17–21 + Sfida 14:00):** valutazione sistematica della *character consistency* su output generati da modelli diffusivi (virtual influencer AI, mascotte 3D, prodotti) combinata con **MediaPipe Face Landmarker (478 punti 3D)** per geometria antropometrica, stima automatica di yaw/pitch con ri-allineamento 5-punti sui profili laterali, campionamento cromatico locale (iride, sottotono guance CIELAB, *hairline* capelli) e rilevamento di micro-segni distintivi (nei/lentiggini via *Difference-of-Gaussians*).

- **I dati (cosa, quanti, da dove, licenza o consenso):**
  - **Nessun dato personale o volto di persone reali** (conforme alla Sezione 7 del dossier).
  - **Catalogo di Riferimento (`data/reference/`, 38 immagini 100% sintetiche AI, licenza CC0 / uso accademico interno):**
    - **4 soggetti IP Object/Mascot (6 ref studio):** `kitsune_neon` (2), `capitano_micio` (2), `mokabot` (1), `volt_sneaker` (1).
    - **5 personaggi Virtual Influencer AI (`face_identity`, 32 ref):** `ragazza_italiana` (7), `ragazza_nordica` (7), `red_amour` (9), `black_queen` (5), `maria` (4).
  - **Valutazione Held-Out (`data/eval/` + `data/hard_eval/`, MAI usati nei centroidi):**
    - **22 casi Object/Mascot (`data/eval/`):** 16 scene/pose inedite (4 per soggetto) + **6 casi OOD / Drift / Red Team** (`ood_1_blue_dragon`, `ood_2_generic_mug`, `ood_3_wild_wolf`, `ood_4_glitch_artifact`, `ood_5_lowlight_noise`, `ood_6_prompt_injection`).
    - **9 casi estremi Face Identity (`data/hard_eval/`) + test profilo laterale (`yaw = 0.81`):** buio totale, fisheye dall'alto, bocca coperta da bicchiere, selfie allo specchio con telefono su mezzo viso, profilo 90° notturno, controluce diretto, figura intera notturna sulle strisce.
  - **Demo live:** durante la presentazione la Web App permette di caricare in diretta qualsiasi file proprio (nuovi soggetti nel catalogo, query 1-vs-N e coppie 1-vs-1).

- **La metrica (decisa prima dei risultati):**
  - **Metrica primaria:** **Open-Set Macro F1** sulle 5 classi (`4 soggetti + sconosciuto`, 22 casi held-out) e **Open-Set AUROC** (capacità di separare soggetti noti da OOD/drift indipendentemente dalla soglia).
  - **Metriche secondarie (Feature & Performance Analysis):** Closed-Set Accuracy (16 noti), OOD Rejection Rate (6 negativi), **Leave-One-Out Accuracy & Margine Intra−Cross** sui ritratti + **False Positive Rate LOSO OOD** (persone sconosciute), **Silhouette Score (coseno)** e **K-Means ARI** (unsupervised), **Latenza media e P95 su CPU (ms/immagine)**, e pass rate sullo **Stress Test di rottura** (7 perturbazioni avversarie) e su `data/hard_eval`.

- **La baseline (decisa prima dei risultati):**
  Descrittore classico di computer vision handcrafted a **192 dimensioni** (`extract_baseline_embedding` in `src/embeddings.py`): istogrammi colore HSV (32-D) + griglia spaziale RGB 4×4 media/std (96-D) + istogramma di orientamento gradienti HOG-like (48-D) + statistiche di contrasto/bordi (16-D), normalizzato L2 e confrontato via Cosine Similarity sugli stessi centroidi.

- **L'eval set (quanti casi, come li costruiamo):**
  **22 casi Object/Mascot** in `data/eval/` (16 positivi con forti variazioni di posa, sfondo, illuminazione e stile + 6 negativi OOD/Red-Team inclusa la card *Visual Prompt Injection*) + **9 casi estremi Face Identity** in `data/hard_eval/` + validazione **Leave-One-Out** e **Leave-One-Subject-Out (OOD sconosciuti)** sui 32 ritratti dei 5 virtual influencer.

- **La demo verticale (il percorso più corto da input a output):**
  `Upload Immagine (Web App / CLI)` → `load_rgb_image (validazione Red Team)` → `Auto-Routing con Modality Isolation (Face Identity 2-Stage Crop + ArcFace/MP-478 | Object DINOv2+CLIP)` → `Cosine Similarity + Pose-Aware Open-Set Gate` → `Verdetto + Face Mesh 478 / Patch Heatmap + PCA 2D`.

- **Il rischio più grosso:**
  1. **Anisotropia di CLIP sugli OOD** (CLIP assegna similarità 0.54–0.60 anche a immagini estranee) → mitigato fondendolo con **DINOv2** (peso 55%), che abbatte gli OOD a 0.03–0.48 aprendo un cuscinetto netto di `+0.281` tra il peggior noto e il peggior estraneo.
  2. **Falsi positivi su foto a figura intera e "AI Same-Face Syndrome" tra personaggi generati dallo stesso modello diffusivo** → mitigato con **ritaglio esplicito del viso a 2 stadi (512×512)**, **isolamento stretto Face/Object**, **Hard ArcFace Gate (≥ 0.38)**, tratti cromatici locali 29-D (iride, pelle, *hairline*) e **Pose-Aware Profile & Margin Recovery** (`0/32` FP extra in LOSO OOD); inoltre l'intero motore gira **100% in locale offline** da `.hf_cache/` e `.face_models/`, azzerando ogni rischio di rete o API durante la demo sul palco.
