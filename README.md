# CreatorID — Comparatore di Immagini AI & Subject Consistency Lab

**Hackathon Finale · Deep Learning, Unsupervised Learning e AI Generativa**
ITS Digital Academy · a.a. 2026/2027
**Team:** Amerigo Di Maria, Rubak Kannankara, Alessio Alaimo

---

## 1. Cosa fa

**CreatorID** è un sistema end-to-end pensato per **Content Creator** che utilizzano AI generativa (Midjourney, Flux, Gemini, Stable Diffusion) e devono verificare che un'immagine generata mantenga fedele l'identità del proprio soggetto (mascotte, personaggio ricorrente, prodotto merch) prima della pubblicazione.

Il sistema integra un **Routing Automatico Dual-Pipeline** che copre tutti e tre i moduli del corso più due *"tecnologie mai viste"* in un'unica Web App locale (ispirata alla nostra *Sfida Audio / VoiceID*) e in una CLI ufficiale:

1. **Deep Learning — Dual-Pipeline Routing (Lab 1–11):**
   - **🧬 Pipeline Face Identity** *(attiva automaticamente su ritratti / virtual influencer AI)*: rilevamento volto **InsightFace SCRFD** + allineamento 5-punti + **ArcFace 512-D (`w600k_r50`, 85%)** + **MediaPipe 478 Tratti & Segni Distintivi (10%)** + **Aligned Face-Crop DINOv2 (5%)**, con matching ibrido **Centroide + Top-2 pose-aware**, **Mean-Centering** di catalogo e **4-Zone Anatomical Patch Similarity** (*Occhi/Sopracciglia, Naso/Zigomi, Bocca/Mascella, Pelle/Segni Distintivi*).
   - **🎨 Pipeline Object / Mascot** *(attiva automaticamente su mascotte 3D, prodotti e merch)*: **DINOv2-small (55%) + CLIP ViT-B/32 (45%)** (896-D), confrontati con **ResNet-50** e **Baseline Handcrafted (HSV+HOG)** + **Patch Cosine Heatmap (16×16)** zero-shot.
2. **Unsupervised Learning (Lab 12–16):** **PCA 2D** separata per spazio volti e spazio oggetti, **Mean-Centering** per rimuovere il modo comune tra ritratti simili, **K-Means (ARI/NMI)** + **Silhouette cosenica** e **Isolation Forest + Z-score cosenico**.
3. **AI Generativa & "Tecnologie Mai Viste" (Lab 17–21 + Sfida 14:00):** **MediaPipe Face Landmarker (478 landmark 3D)** per geometria antropometrica e micro-segni locali (iride, sottotono pelle CIELAB, contrasto sopracciglia, nei/lentiggini) + **Immagini dentro il Prompt** via **Gemini Vision API** (`gemini-flash-lite-latest`), specializzata in audit fisionomico quando la pipeline Face Identity è attiva, con cache SHA-1 su disco (`cache_vision_llm.json`) e fallback locale offline.

---

## 2. Come si lancia

### Prerequisiti
```bash
cd hackathon_creator_id
pip install -r requirements.txt
cp .env.example .env  # inserisci la tua GEMINI_API_KEY (opzionale: senza chiave usa il fallback locale)
```

### A) Avvio Web App Demo Live (FastAPI, stile Sfida Audio)
```bash
python3 -m uvicorn web_app.app:app --host 127.0.0.1 --port 8000
```
Apri nel browser: **`http://127.0.0.1:8000`**

Funzionalità live dell'interfaccia:
- **🎯 Modalità 1-vs-N (Catalogo Creator):** trascina o incolla (`⌘V / Ctrl+V`) un'immagine generata (o clicca uno dei 22 campioni held-out/OOD) → identificazione istantanea con slider soglia live, 5 backbone a confronto, Patch Heatmap, mappa PCA 2D, Anomaly Detection e Gemini Vision Critic.
- **⚖️ Modalità 1-vs-1 (Confronto Diretto):** carica in diretta **qualsiasi** coppia *(Riferimento A vs Generata B)* senza pre-addestramento.
- **📦 Catalogo Live (Upload Soggetti):** aggiungi in diretta nuovi soggetti (1–5 foto di riferimento) o elimina soggetti esistenti: i centroidi e la mappa PCA 2D si ricalcolano in <1 secondo.
- **📊 Feature & Performance Analysis:** dashboard interattiva con tutte le tabelle e i 6 grafici HD generati dal benchmark.

### B) Funzione Ufficiale CLI (`predici.py` — Source of Truth `creator_id.py`)
```bash
# Identificazione 1-vs-N su catalogo (stampa il nome del soggetto oppure 'sconosciuto')
python3 predici.py data/eval/kitsune_neon/eval_1_unseen_quadruped.jpg

# Confronto diretto 1-vs-1 tra due immagini
python3 predici.py --compare data/reference/mokabot/ref_1.jpg data/eval/mokabot/eval_2_retro_poster.jpg
```

### C) Rigenerazione Completa della Feature & Performance Analysis
```bash
python3 evaluate_benchmark.py
```

---

## 3. Numeri Chiave (Eval Set Held-Out: 22 casi = 16 noti + 6 OOD/Red-Team)

| Metrica | Baseline (HSV+HOG 192-D) | **CreatorID Fusion (DINOv2+CLIP 896-D)** |
|---|---:|---:|
| **Closed-Set Accuracy (16 noti)** | 62.5% | **100.0%** |
| **Open-Set Macro F1 (22 casi)** | 47.6% | **100.0%** (+52.4 pt) |
| **Open-Set AUROC** | 0.438 | **1.000** |
| **OOD / Red-Team Rejection (6 casi)** | 33.3% (2/6) | **100.0% (6/6)** |
| **Silhouette Score Cosine (Unsupervised)** | -0.118 | **+0.694** |
| **K-Means ARI (senza etichette)** | -0.095 | **+1.000** |
| **Latenza Media su CPU** | 5.2 ms | **80.6 ms** (~12.4 img/s) |

Tutti i dettagli, le tabelle per soggetto e i grafici sono in [`risultati.md`](risultati.md).

---

## 4. Ambito, Limiti Dichiarati e Cosa NON Faremmo in Produzione

- **Dove il sistema regge bene:** cambi radicali di sfondo (studio → cyberpunk/spazio/poster), cambi di illuminazione fino a `-80%`, rumore sensore forte (`σ=68`), pose nuove (es. bipede → quadrupede), rigetto di trappole di dominio (tazza vs `mokabot`, lupo vs `kitsune_neon`) e attacchi di **Visual Prompt Injection**.
- **Dove il sistema sbaglia / cede (verificato nello Stress Test):**
  1. **Sfocatura estrema (`Gaussian blur r=14`):** la cosine DINOv2 cala da `0.86` a `0.49`, facendo cedere 3 casi su 4 sotto soglia `0.62`.
  2. **Occlusione centrale (>60% area) e ritagli marginali (<15% area):** l'embedding globale perde il soggetto e scende a `0.35–0.42` (0/4).
  3. **Recolor / inversione cromatica completa:** i Vision Transformer restano troppo invarianti al colore (`0.78` anche in negativo); per brand sensibili alla palette esatta va sempre affiancato il controllo RGB + Gemini Vision Critic.
  4. **Scene multi-soggetto:** con due personaggi affiancati, il vettore globale media le identità; in produzione servirebbe un detector preliminare (es. GroundingDINO / YOLO) per ritagliare ogni soggetto prima dell'embedding.
- **Cosa NON faremmo in produzione così com'è:**
  - Non useremmo il sistema su **volti di persone reali** senza consenso esplicito, valutazione di bias demografici e un encoder facciale dedicato (ArcFace/InsightFace).
  - Non salveremmo file caricati in locale su filesystem senza autenticazione, rate-limiting e pulizia periodica; servirebbe un vector database dedicato (Qdrant/pgvector) per cataloghi oltre i 1.000 soggetti.

---

## 5. Struttura della Cartella di Consegna

- `creator_id.py` — Unica Source of Truth (`predici`, `identifica`, `predici_dettagliato`, `compara_coppia`, gestione catalogo live)
- `predici.py` — Interfaccia CLI ufficiale
- `evaluate_benchmark.py` — Suite completa di Feature & Performance Analysis + Stress Test
- `src/` — Moduli `config.py`, `image_utils.py`, `embeddings.py`, `unsupervised.py`, `vision_critic.py`
- `web_app/` — Server FastAPI e dashboard dark-glass (`app.py`, `templates/index.html`, `static/`)
- `data/` — `reference/` (6 immagini studio) + `eval/` (22 casi held-out inclusi OOD e Visual Prompt Injection)
- `metrics/` — CSV, JSON e 6 grafici HD della valutazione
- `canvas.md`, `registro.md`, `risultati.md`, `redteam_readiness.md` — Documenti obbligatori dell'hackathon

---

## 6. Uso dell'AI (Policy Copilota)

L'assistente AI è stato usato come copilota per scaffolding del codice, generazione degli asset sintetici privi di dati personali e impaginazione dei grafici/report. Il team ha controllato personalmente lo split senza leakage, ispezionato visivamente gli asset (correggendo un artefatto di scontorno nello script di compositing), rieseguito tutti i benchmark in locale e verificato dal vivo sia le difese Red Team sia i casi limite. Il dettaglio completo (inclusi gli errori trovati e corretti) è documentato in [`registro.md`](registro.md).

---

## 7. Licenza

Il codice sorgente e la documentazione di **CreatorID** sono rilasciati sotto **[MIT License](LICENSE)** (`Copyright (c) 2026 Amerigo Di Maria, Rubak Kannankara, Alessio Alaimo`).
I pesi pre-addestrati scaricati a runtime in locale (DINOv2, CLIP, ResNet-50, MediaPipe Face Landmarker, InsightFace `buffalo_l` — esclusi dal repository) restano soggetti alle rispettive licenze upstream (uso accademico/non-commerciale per `buffalo_l`).
