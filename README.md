# g10 – Baches Perú AI

| | |
|---|---|
| **Grupo** | g10* |
| **Integrantes** | Benavidez Yzquierdo Sanchez (`@BenavidezYzquierdoSanchez`), Jeson Daniel Chambi Aguilar (`@jensonchambi>`) |
| **Cliente** | Subgerencia de Infraestructura Vial y Mantenimiento Urbano de una Municipalidad Provincial peruana (caso aplicado basado en flujos reales de inspección municipal; replicable en Unidades Zonales de Provías) |
| **Modalidad** | Multimodal (Visión Computacional Edge/Lab + LLM/VLM con RAG Normativo y Agente) |
<<<<<<< HEAD
| **Estado** | CP1 ☑ · CP2 ☑ · Artículo ☑ · CP3 ☐ · CP4 ☐ · Final ☐ |
=======
| **Estado** | CP1 ☑ · CP2 ☑ · Artículo ☑  · CP3 ☐ · CP4 ☐ · Final ☐ |
>>>>>>> ccca6df79d64f1e1908d2ec11be91cee6952df35

---

## 1. Problema y cliente (CP1)

El deterioro del pavimento asfáltico en las vías urbanas e interurbanas del Perú afecta la seguridad vial, incrementa los costos vehiculares y sobrecarga la fiscalización municipal. El Sistema Nacional de Carreteras comprende **182,674.2 km** (MTC, 2024) en entornos heterogéneos de Costa, Sierra y Selva. Como evidencia institucional reciente, la Contraloría General de la República (Informe N.° 027-2026-OCI/0472-SVC, 25 sep. 2026) constató **187 baches en solo 24 puntos urbanos** de Tacna.

Actualmente, el inventario vial se ejecuta mediante recorridos manuales, fotografías aisladas sin geolocalización consolidada ni máscara de severidad y redacción artesanal de informes técnicos, generando subjetividad, pérdida de horas-hombre y baja trazabilidad ante órganos de control (OCI / Contraloría). En un piloto de campo con nuestra aplicación móvil inicial (*Baches Perú*), se registraron **57 reportes reales** (35 baja, 17 media, 5 alta) a ~5 FPS, confirmando que el cuello de botella remanente es filtrar posibles falsos positivos (charcos, lluvia, noche) y redactar el dictamen técnico citando la normativa del MTC.

**Métricas de éxito:**
- **Visión Computacional (CV):** `mAP@0.5` (Box y Mask), `F1-Score`, `Precision` y `Recall` sobre el hold-out agrupado sin fuga (828 imágenes / 2,530 instancias) y evaluación explícita de robustez en el conjunto nocturno disjunto (120 frames).
- **Despliegue Edge:** Latencia de inferencia `< 200 ms` por fotograma (`~5 FPS`) en smartphone Android de gama media con modelo cuantizado `INT8`.
- **Capa Generativa (RAG + Agente):** Fidelidad y trazabilidad de citas normativas del MTC (evaluación RAGAS + auditoría manual en 25 escenarios reales), relevancia técnica (escala 1–5), tasa de éxito de llamadas a herramientas Pydantic, resistencia a *prompt injection* y validación práctica con al menos un ingeniero/supervisor vial.

**PEAS del agente/aplicación**

| Desempeño | Entorno | Actuadores | Sensores |
|---|---|---|---|
| `mAP@0.5` (Box/Mask), `Recall` en día/noche, latencia Edge (`~5 FPS`), fidelidad de citas MTC, tasa de éxito de herramientas, 0 decisiones críticas sin revisión humana (HITL) | Carreteras urbanas e interurbanas del Perú (Costa, Sierra y Selva; luz diurna, lluvia, contraluz y noche) y gabinete de ingeniería vial municipal | Máscaras poligonales y severidad visual en pantalla Android; exportación Room/CSV; Ficha Técnica de Inspección Vial con citas MTC, matriz de priorización GPS y alertas de incertidumbre/calibración | Cámara frontal de smartphone en parabrisas (CameraX), módulo GPS (`lat/lon`, `±m`), archivos CSV/JSON de campo, imágenes de evidencia y consultas del ingeniero vial |

---

## 2. Artículos científicos base (CP1 · validados por el profesor)

El proyecto se apoya en dos artículos complementarios que abordan la detección de peligros viales en contextos de países en desarrollo:

### Artículo principal (adaptación directa)
- **Referencia:** A. De la Cruz-Moran et al., *"QHAWAY: An Instance Segmentation and Monocular Distance Estimation ADAS for Vulnerable Road Users in Informal Andean Urban Corridors,"* *Sensors*, vol. 26, no. 8, Art. no. 2569, 2026.  
  https://doi.org/10.3390/s26082569

  - **Idea central:** Sistema ADAS basado en segmentación de instancias y estimación monocular de distancia, diseñado específicamente para corredores urbanos andinos informales (Ayacucho, Perú). Demuestra que las condiciones reales de captura en Latinoamérica requieren evaluación más allá de cajas aisladas y atención a las limitaciones geométricas monoculares.
  - **Qué reproducimos o adaptamos:** Adoptamos el enfoque de segmentación de instancias desde vista vehicular frontal y la estimación monocular referencial, adaptándolo a la detección monoclase de baches en carreteras peruanas con **YOLO26s-seg** (laboratorio) y **YOLO26n-seg INT8** (Android). Incorporamos un protocolo estricto de partición agrupada por sesión sin fuga temporal, evaluación multiesemilla (3 seeds), prueba nocturna disjunta y una capa generativa RAG/Agente que traduce las máscaras en dictámenes normativos del MTC.

### Artículo complementario (arquitectura y despliegue móvil)
- **Referencia:** A. S. Mashrafi et al., *"RoadGuard: A Real-Time Mobile-Based Road-Hazard Detection, Warning, and Hazard-Aware Route Recommendation System,"* *Systems and Soft Computing*, vol. 9, Art. no. 200616, 2026.  
  https://doi.org/10.1016/j.ssc.2026.200616

  - **Idea central:** Sistema móvil Android en tiempo real que combina YOLOv8n INT8 TensorFlow Lite con sensores del smartphone (GPS, acelerómetro, giroscopio) para detectar peligros de superficie de carretera, generar advertencias y recomendar rutas de menor densidad de peligros.
  - **Qué tomamos como referencia:** El enfoque de despliegue edge móvil cuantizado, la fusión ligera de sensores con visión y la idea de persistencia geográfica de peligros. Aunque RoadGuard trabaja con detección por bounding box (5 clases), su arquitectura de sistema completo en smartphone refuerza la viabilidad de nuestro despliegue Android con YOLO26n-seg INT8.

### Referencia de arquitectura de modelo
- G. Jocher et al., *"Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models,"* 2026 (`arXiv:2606.03748`).

**Síntesis:** QHAWAY aporta el enfoque de segmentación de instancias y estimación monocular en contexto andino informal; RoadGuard aporta la referencia de sistema móvil edge completo. Nuestro trabajo combina ambos al enfocarse en la detección monoclase de baches en carreteras peruanas, con un protocolo de evaluación más estricto (sin fuga temporal + prueba nocturna) y una capa generativa RAG/Agente para dictámenes normativos del MTC.

---

## 3. Datos (CP2)

El proyecto mantiene estrictamente separados tres repositorios de datos:

1. **Conjunto de Datos Base (Visión Computacional — `potholes peru 2026`):**
   - **Fuente y acceso:** Corpus peruano propio capturado desde parabrisas con smartphone en Costa, Sierra y Selva. El hold-out de prueba (828 imágenes con objetos / 2,530 instancias) y el conjunto nocturno (120 frames) están publicados abiertamente en Zenodo ([doi:10.5281/zenodo.23028710](https://doi.org/10.5281/zenodo.23028710)) y GitHub ([BenavidezYzquierdoSanchez/data_pothole](https://github.com/BenavidezYzquierdoSanchez/data_pothole)). Ver `data/README.md` para instrucciones de descarga.
   - **Tamaño y clases:** **12,443 imágenes** totales y **24,672 polígonos** (segmentación binaria: Clase 1 `Pothole`, Clase 0 `Background`). Incluye **8,278 imágenes positivas (66.5%)** y **4,164 imágenes negativas (33.5%)** de vía sin baches para reducir falsos positivos ante sombras, parches asfálticos y tapas de buzón.
   - **Preprocesamiento y limpieza:** Exclusión de fotogramas con oclusión `> 50%`, *motion blur* severo y redundancia temporal (`SSIM > 0.98`). Anotación poligonal en Roboflow asistida por SAM. Aumento controlado (`3x` solo en entrenamiento): zoom `0–20%`, rotación `±7°`, tono `±15%`, saturación `±25%`, exposición `±10%` y ruido en hasta `0.1%` de píxeles (sin GANs).
   - **Partición sin fuga (80/10/10 agrupada por captura):** `9,953` entrenamiento / `1,244` validación / `1,245` prueba (de las cuales `828` contienen objetos y `2,530` instancias para el benchmark oficial). Adicionalmente, **120 fotogramas nocturnos disjuntos** fuera del split para evaluar degradación lumínica.
   - **Privacidad y riesgos:** Difuminado sistemático de rostros y placas vehiculares en cumplimiento de la **Ley N.° 29733** (Protección de Datos Personales del Perú). Sesgo conocido: subrepresentación de escenas nocturnas y lluvia intensa.

2. **Corpus Documental del RAG (Normativa Vial):** Manual de Carreteras — Mantenimiento o Conservación Vial (MTC), Especificaciones Técnicas Generales EG-2013 (MTC), Manual de Pavimentos y criterios PCI (ASTM D6433).
3. **Base de Datos Operativa:** Room (SQLite en Android) y exportaciones CSV/JSON de *Baches Perú* (GPS, Track ID, confianza, `A_px`, `A_rel`, severidad visual y recortes de evidencia).

---

## 4. Línea base (CP2)

Para establecer una referencia comparable sobre exactamente el mismo hold-out agrupado (`828` imágenes con objetos / `2,530` instancias), se evalúan pesos preentrenados estándar (sin ajuste al dominio peruano, donde la clase `pothole` no existe en COCO) y el modelo de referencia arquitectónica **YOLO11s-seg** (`Ultralytics 8.4.x`, 113 capas, 10,067,203 parámetros, `19.59 MiB`, `9.3 ms/img` en Tesla T4). Como referencia exploratoria Transformer se entrenó `RF-DETR-seg-nano` (100 épocas, `128 MiB`, reportado solo en validación EMA).

| Modelo | Box mAP@0.5 | Mask mAP@0.5 | Observaciones |
|---|---|---|---|
| Preentrenado COCO (zero-shot) | `0.000` *(pendiente log CP2)* | `0.000` *(pendiente log CP2)* | Sin clase `pothole` nativa en COCO; justifica el ajuste fino |
| **YOLO11s-seg** (`exp-v11.pt`, 1 seed) | **0.777** | **0.733** | Línea base arquitectónica en el mismo hold-out agrupado (828 img) |
| RF-DETR-seg-nano (validación EMA) | `0.567` | `0.568` | Referencia exploratoria (100 épocas; no evaluado en hold-out 828) |

---

## 5. Mejora sobre la línea base (CP3)

- **Mejora acordada:** Ajuste fino completo de **YOLO26s-seg** (`Ultralytics 8.4.x`, `960 px`, `batch=27`, `150 épocas`, `mask_ratio=2`, `warmup_bias_lr=0.0`) evaluado en **3 semillas independientes (42, 43 y 44)** para cuantificar estabilidad estocástica, exportación cuantizada **INT8 (YOLO26n-seg, 3.24 MB)** para despliegue móvil Edge, y experimento focalizado de robustez/análisis en el escenario nocturno (120 frames) *(acordado con el profesor en CP1/CP2)*. Detalles en `docs/experiments.md`.

| Modelo / versión | Box mAP@0.5 | Mask mAP@0.5 | Δ vs. línea base (YOLO11s-seg) |
|---|---|---|---|
| Línea base: YOLO11s-seg (1 seed) | `0.777` | `0.733` | — |
| **YOLO26s-seg (Seed 42 — referencia `exp-v3.pt`)** | **0.796** | **0.768** | `+0.019` Box / `+0.035` Mask |
| **YOLO26s-seg (Media ± DE, 3 seeds: 42/43/44)** | **0.775 ± 0.021** | **0.735 ± 0.029** | `-0.002` Box / `+0.002` Mask |
| YOLO26s-seg (Test Nocturno, 120 fr. disjuntos, 3s) | `0.183 ± 0.013` | `0.170 ± 0.007` | Degradación severa por dominio lumínico (Recall ~0.19–0.23) |

*Perfil completo de referencia (YOLO26s-seg Seed 42 en 828 img / 2,530 inst.):* Precision `0.820` (Box) / `0.812` (Mask), Recall `0.748` / `0.710`, F1 `0.782` / `0.758`, mAP@0.75 `0.555` / `0.446`, mAP@0.5–0.95 `0.519` / `0.440`. Brecha Validación (`0.806`/`0.774`) → Test (`0.796`/`0.768`) de apenas `-1.0` y `-0.6` pp.

---

## 6. Aplicación con LLM/VLM: RAG y/o agentes (CP4)

**Baches Perú Copilot** integra los registros exportados por la app Android *Baches Perú* (o imágenes directas en la interfaz web) con un **Agente LLM/VLM** respaldado por **RAG Normativo del MTC**:

```text
[App Android "Baches Perú" (YOLO26n-seg INT8, ~5 FPS, Room/CSV)]
                         │
                         ▼
   usuario (Ingeniero Vial) → app/ (Streamlit / Gradio)
                         │
                         ├─► Inferencia CV (YOLO26s-seg) → A_px, A_rel, máscara
                         │
                         ▼
              Orquestador Agente (LLM/VLM)
                ├──► Recuperador Híbrido RAG (Coseno + BM25, top-k=5)
                │      └─► ChromaDB/FAISS (multilingual-e5-base / bge-m3)
                │            └─► Corpus MTC (Conservación, EG-2013, PCI)
                └──► Herramientas Pydantic (solo lectura):
                       1. parse_baches_csv()
                       2. analyze_visual_context()   # alerta noche/lluvia/charcos
                       3. query_mtc_normativa()
                       4. build_inspection_report()
                         │
                         ▼
   [Ficha Técnica de Inspección Vial con citas MTC + Priorización GPS + Firma HITL]
```

- **Chunking y recuperación:** Fragmentación jerárquica por sección normativa (`600 tokens`, solapamiento `100 tokens`) preservando metadatos de documento, capítulo, artículo/tabla y página; búsqueda híbrida densa + léxica BM25 (`top-k=5`).
- **Control humano (HITL):** El agente opera en modo solo lectura/generación de borrador técnico, añade advertencia obligatoria sobre mediciones monoculares no calibradas y exige validación del ingeniero vial.

---

## 7. Resultados, riesgos y limitaciones (Final)

- **Hallazgos principales:** El protocolo de partición agrupada controla eficazmente la fuga temporal (brecha Val→Test ≤ 1.0 pp). La variabilidad inter-semilla alcanza 4.1 pp en Box mAP@0.5 (`0.796` a `0.755`), demostrando la importancia de reportar media ± DE. En el borde, `YOLO26n-seg INT8` (`3.24 MB`) opera a `166–170 ms` (`~5 FPS`) en Honor X8c 5G y Samsung A32 5G.
- **Análisis de errores:** La precisión supera al recall (`0.820` vs. `0.748`); predominan falsos negativos en baches lejanos o de bajo contraste y falsos positivos residuales en charcos especulares o lluvia sobre el parabrisas. En los 120 fotogramas nocturnos inéditos el recall colapsa (~`0.19–0.23`), limitando el uso confiable a horario diurno.
- **Limitaciones:** Latencia móvil medida en dos dispositivos de prueba; `YOLO11s-seg` en una semilla; `RF-DETR-seg-nano` solo en validación EMA; longitudes/áreas en pantalla (`MONOCULAR_GROUND_PLANE_V1`) son estimaciones monoculares preliminares, no mediciones topográficas certificadas.
- **Riesgos éticos y seguridad:**
  - *Privacidad:* Difuminado de rostros y placas (Ley N.° 29733).
  - *Alucinaciones normativas:* Mitigadas con RAG citado, temperatura baja (`0.1–0.2`) y revisión humana obligatoria.
  - *Seguridad LLM:* Suite `eval/security_tests.py` contra *prompt injection* directo e indirecto (p. ej., textos maliciosos en campos CSV), delimitación XML/JSON de entradas no confiables y validación estricta Pydantic. Cero secretos versionados (`.env` en `.gitignore`).

---

## 8. Cómo ejecutar

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # completar las variables (nunca subir .env)
python -m pytest             # pruebas rápidas y validación de esquemas/seguridad
python app/app.py            # interfaz web de demostración (CV + Baches Perú Copilot)
```

*Código fuente de la aplicación móvil Android nativa:* [github.com/yzquierdo1802-cpu/pothole_android_yolo26n](https://github.com/yzquierdo1802-cpu/pothole_android_yolo26n).

---

## 9. Informe final (Final)

- Proyecto en Overleaf (enlace de lectura): `https://www.overleaf.com/read/<pendiente-entrega-final>`
- PDF: `docs/report/final-report.pdf`

---

## 10. Créditos y licencias

| Recurso / Componente | Origen | Licencia | Contribución del Grupo |
|---|---|---|---|
| **Ultralytics YOLO26 / YOLO11** | Ultralytics 8.4.x | AGPL-3.0 | Ajuste fino multiesemilla (42/43/44), evaluación sin fuga y cuantización INT8 |
| **TensorFlow Lite / Android CameraX** | Google | Apache-2.0 | Desarrollo completo de la app nativa *Baches Perú* (Room, GPS, ROI, UI) |
| **Segment Anything Model (SAM) / Roboflow** | Meta AI / Roboflow | Apache-2.0 | Captura en Costa/Sierra/Selva, limpieza `SSIM`, anonimización y etiquetado |
| **LLM/VLM y Embeddings (`multilingual-e5-base` / `bge-m3`)** | Google / Qwen / Hugging Face | API gratuita / Apache-2.0 / MIT | Diseño del corpus RAG MTC, herramientas Pydantic, agente Copilot y tests de seguridad |
| **Corpus `potholes peru 2026` (hold-out + noche)** | Desarrollo propio del grupo | Acceso abierto académico (Zenodo) | Recolección, curación, partición agrupada 80/10/10 y publicación abierta |

---

## 11. Bitácora de entregas

| Entrega | PR | Tag | Fecha |
|---|---|---|---|
| CP1 | `#<n>` | `cp1` | 04/12/2026 |
| CP2 | `#<n>` | `cp2` | 11/12/2026 |
| CP3 | `#<n>` | `cp3` | 25/12/2026 *(entrega anticipada opcional)* |
| CP4 | `#<n>` | `cp4` | 01/01/2027 *(entrega anticipada opcional)* |
| Final | `#<n>` | `final` | 09/01/2027 |
