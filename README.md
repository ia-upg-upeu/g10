# g10 – Segmentación de Instancias INT8 en el Borde con Homografía ArUco y Auditoría RAG-VLM para Inventario de Baches

> **Sistema:** *Baches Perú AI* · **Título en inglés:** *Edge INT8 Instance Segmentation with ArUco Homography and Normative RAG-VLM for Automated Pothole Inventory*
| | |
|---|---|
| **Grupo** | g10 |
| **Título científico** | Segmentación de Instancias INT8 en el Borde con Homografía ArUco y Auditoría RAG-VLM para Inventario de Baches |
| **Integrantes** | Benavidez Yzquierdo Sanchez (`@BenavidezYzquierdoSanchez`), Jeson Daniel Chambi Aguilar (`@jensonchambi`) |
| **Cliente** | Subgerencia de Infraestructura Vial y Mantenimiento Urbano de una Municipalidad Provincial peruana (caso aplicado basado en flujos reales de inspección municipal; replicable en Unidades Zonales de Provías) |
| **Modalidad** | Multimodal (Visión Computacional Edge/Lab + Homografía ArUco IPM + Auditoría Normativa RAG-VLM) |
| **Estado** | CP1 ☑ · CP2 ☑ · Artículo ☑ · CP3 ☑ · CP4 ☐ · Final ☐ |

---

## 1. Problema y cliente (CP1)

El deterioro del pavimento asfáltico en las vías urbanas e interurbanas del Perú afecta la seguridad vial, incrementa los costos vehiculares y sobrecarga la fiscalización municipal. El Sistema Nacional de Carreteras comprende **182,674.2 km** (MTC, 2024) en entornos heterogéneos de Costa, Sierra y Selva. Como evidencia institucional reciente, la Contraloría General de la República (Informe N.° 027-2026-OCI/0472-SVC, 25 sep. 2026) constató **187 baches en solo 24 puntos urbanos** de Tacna.

Actualmente, el inventario vial se ejecuta mediante recorridos manuales, fotografías aisladas sin geolocalización consolidada ni máscara de severidad y redacción artesanal de informes técnicos, generando subjetividad, pérdida de horas-hombre y baja trazabilidad ante órganos de control (OCI / Contraloría). En un piloto de campo con nuestra aplicación móvil (*Baches Perú*), se registraron **57 reportes reales** (35 baja, 17 media, 5 alta) a ~5 FPS (`166–190 ms`), confirmando que el reto clave consiste en mantener alta precisión geométrica sin duplicados, filtrar posibles falsos positivos (charcos, lluvia, noche) y redactar el dictamen técnico citando la normativa peruana vigente (**CE.010** y **MCV MTC**).

**Métricas de éxito:**
- **Visión Computacional (CV):** `mAP@0.5` (Box y Mask), `F1-Score`, `Precision` y `Recall` sobre el hold-out agrupado sin fuga (828 imágenes / 2,530 instancias) y evaluación explícita de robustez en el conjunto nocturno disjunto (120 frames).
- **Despliegue Edge:** Latencia de inferencia `< 200 ms` por fotograma (`5–14 FPS`) en smartphone Android con modelo cuantizado **Full INT8 (`3.25 MB`, 512 px)**, medición estabilizada por consenso de 3 cuadros y guardado único por bache físico.
- **Capa Generativa (RAG + Agente):** Fidelidad y trazabilidad de citas normativas (**CE.010** y **MCV MTC**, evaluación RAGAS + auditoría manual en 25 escenarios reales), relevancia técnica (escala 1–5), tasa de éxito de llamadas a herramientas Pydantic, resistencia a *prompt injection* y validación práctica con al menos un ingeniero/supervisor vial.

**PEAS del agente/aplicación**

| Desempeño | Entorno | Actuadores | Sensores |
|---|---|---|---|
| `mAP@0.5` (Box/Mask), `Recall` en día/noche, latencia Edge (`166–190 ms`), estabilidad de máscara y guardado único (`✓`), fidelidad de citas CE.010/MTC, tasa de éxito de herramientas, 0 decisiones críticas sin revisión humana (HITL) | Carreteras urbanas e interurbanas del Perú (Costa, Sierra y Selva; luz diurna, lluvia, contraluz y noche) y gabinete de ingeniería vial municipal | Máscaras poligonales suavizadas (Chaikin) y severidad visual en pantalla Android a 60 FPS; exportación nativa **Excel `.xlsx`**, CSV, JSON+siluetas y Ficha Técnica PDF con citas CE.010/MTC, matriz de priorización GPS y alertas de incertidumbre/calibración | Cámara trasera/frontal de smartphone en parabrisas (CameraX `RGBA_8888`), sensor fotométrico (`Lum`, `Refl`), calibración **ArUco IPM (2.5 × 5.0 m)**, módulo GPS WGS84 (`lat/lon`, `±m`), archivos CSV/JSON de campo y consultas del ingeniero vial |

---

## 2. Artículos científicos base (CP1 · validados por el profesor)

El proyecto se apoya en dos artículos complementarios y la referencia arquitectónica de YOLO26 para abordar la detección de peligros viales en contextos latinoamericanos:

### Artículo principal (adaptación directa)
- **Referencia:** A. De la Cruz-Moran et al., *"QHAWAY: An Instance Segmentation and Monocular Distance Estimation ADAS for Vulnerable Road Users in Informal Andean Urban Corridors,"* *Sensors*, vol. 26, no. 8, Art. no. 2569, 2026.  
  https://doi.org/10.3390/s26082569

  - **Idea central:** Sistema ADAS basado en segmentación de instancias y estimación monocular de distancia, diseñado específicamente para corredores urbanos andinos informales (Ayacucho, Perú). Demuestra que las condiciones reales de captura en Latinoamérica requieren evaluación más allá de cajas aisladas y atención a las limitaciones geométricas monoculares.
  - **Qué reproducimos o adaptamos:** Adoptamos el enfoque de segmentación de instancias desde vista vehicular frontal y la estimación geométrica, adaptándolo a la detección monoclase de baches en carreteras peruanas con **YOLO26s-seg** (laboratorio) y **YOLO26n-seg Full INT8** (Android). Incorporamos partición agrupada por sesión sin fuga temporal, validación multiesemilla (3 seeds), prueba nocturna disjunta, calibración **ArUco IPM (2.5 × 5.0 m)** y una capa generativa **RAG (CE.010 / MCV MTC) + Qwen-VL**.

### Artículo complementario (arquitectura y despliegue móvil)
- **Referencia:** A. S. Mashrafi et al., *"RoadGuard: A Real-Time Mobile-Based Road-Hazard Detection, Warning, and Hazard-Aware Route Recommendation System,"* *Systems and Soft Computing*, vol. 9, Art. no. 200616, 2026.  
  https://doi.org/10.1016/j.ssc.2026.200616

  - **Idea central:** Sistema móvil Android en tiempo real que combina YOLOv8n INT8 TensorFlow Lite con sensores del smartphone (GPS, acelerómetro, giroscopio) para detectar peligros de superficie de carretera, generar advertencias y recomendar rutas de menor densidad de peligros.
  - **Qué tomamos como referencia:** El despliegue edge móvil cuantizado, la fusión ligera de sensores con visión y la persistencia geográfica de peligros. Evolucionamos de detección por *bounding box* a **segmentación de instancias Full INT8 (`YOLO26n-seg 512 px`, 3.25 MB)** en CameraX nativo con consenso multi-cuadro, bloqueo anti-duplicados y exportación directa a Excel `.xlsx` y PDF normativo.

### Referencia de arquitectura de modelo
- G. Jocher et al., *"Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models,"* 2026 (`arXiv:2606.03748`).

### Mejoras de Baches Perú AI frente a los artículos de referencia

| Referencia Base | Alcance y Limitación | Mejora Aplicada en **Baches Perú AI** |
|---|---|---|
| **QHAWAY** *(De la Cruz-Moran et al., Sensors, 2026)* | Segmentación con YOLO26 y geometría monocular básica; sin evaluación multi-semilla ni capa normativa automatizada. | **Validación en 3 semillas** sin fuga temporal (`0.775 ± 0.021` Box / `0.735 ± 0.029` Mask), test nocturno disjunto, **ArUco IPM (2.5 × 5.0 m)** y **RAG (CE.010 / MCV MTC) + Qwen-VL**. |
| **RoadGuard** *(Mashrafi et al., Syst. Soft Comput., 2026)* | Detección Android basada solo en cajas delimitadoras (`YOLOv8n`), sin área real de máscara, sin anti-duplicados ni reportes normativos. | **Segmentación Full INT8 (`YOLO26n-seg 512 px`, 3.25 MB)** en CameraX nativo (`RGBA_8888`), limpieza morfológica `3×3` + LCC + Chaikin, **consenso de 3 cuadros (guardado único)** y exportación **Excel `.xlsx` / PDF**. |
| **YOLO26** *(Jocher et al., Ultralytics, 2026)* | Modelo generalista (COCO) sin adaptación a vías peruanas, baja luz nocturna extrema ni criterios de conservación vial. | **Fine-tuning monoclase (`0: Pothole`)** a 150 épocas (960 px), contraste controlado frente a **YOLO11s-seg** y **Enfoque Calzada 1:1** (~2× mayor nitidez en baches lejanos). |

---

## 3. Datos (CP2)

El proyecto mantiene estrictamente separados tres repositorios de datos:

1. **Conjunto de Datos Base (Visión Computacional — `potholes peru 2026`):**
   - **Fuente y acceso:** Corpus peruano propio capturado desde parabrisas con smartphone en Costa, Sierra y Selva. El hold-out de prueba (828 imágenes con objetos / 2,530 instancias) y el conjunto nocturno (120 frames) están publicados abiertamente en Zenodo ([doi:10.5281/zenodo.23028710](https://doi.org/10.5281/zenodo.23028710)) y GitHub ([BenavidezYzquierdoSanchez/data_pothole](https://github.com/BenavidezYzquierdoSanchez/data_pothole)). Ver `data/README.md` para instrucciones de descarga.
   - **Tamaño y clases:** **12,443 imágenes** totales y **24,672 polígonos** (segmentación binaria: Clase 1 `Pothole`, Clase 0 `Background`). Incluye **8,278 imágenes positivas (66.5%)** y **4,164 imágenes negativas (33.5%)** de vía sin baches para reducir falsos positivos ante sombras, parches asfálticos y tapas de buzón.
   - **Preprocesamiento y limpieza:** Exclusión de fotogramas con oclusión `> 50%`, *motion blur* severo y redundancia temporal (`SSIM > 0.98`). Anotación poligonal en Roboflow asistida por SAM. Aumento controlado (`3x` solo en entrenamiento): zoom `0–20%`, rotación `±7°`, tono `±15%`, saturación `±25%`, exposición `±10%` y ruido en hasta `0.1%` de píxeles (sin GANs).
   - **Partición sin fuga (80/10/10 agrupada por captura):** `9,953` entrenamiento / `1,244` validación / `1,245` prueba (de las cuales `828` contienen objetos y `2,530` instancias para el benchmark oficial). Adicionalmente, **120 fotogramas nocturnos disjuntos** fuera del split para evaluar degradación lumínica.
   - **Privacidad y riesgos:** Difuminado sistemático de rostros y placas vehiculares en cumplimiento de la **Ley N.° 29733** (Protección de Datos Personales del Perú). Sesgo conocido: subrepresentación de escenas nocturnas y lluvia intensa.

2. **Corpus Documental del RAG (Normativa Vial):** Norma Técnica **CE.010 Pavimentos Urbanos** (D.S. N.° 010-2010-VIVIENDA — Art. 1.6, Tabla 30, lisura máx. 10 mm), **Manual de Carreteras: Mantenimiento o Conservación Vial — MCV MTC** (R.D. N.° 08-2014-MTC/14 y R.D. N.° 05-2016-MTC/14 — Nivel de servicio 0 % baches, Tabla 4-8, Tablas 4.11–4.16, Secciones 410 y 415), Especificaciones Técnicas Generales EG-2013 y criterios PCI (ASTM D6433).
3. **Base de Datos Operativa:** Almacenamiento local Android y exportaciones nativas **Excel `.xlsx`** (`Resumen_MTC` + `Registro_Baches`), CSV y JSON+siluetas de *Baches Perú* (GPS WGS84, Track ID, confianza, `A_px`, `A_rel`, dimensiones IPM/monoculares, severidad visual, veredicto VLM y recortes de evidencia).

---

## 4. Línea base (CP2)

Para establecer una referencia comparable sobre exactamente el mismo hold-out agrupado (`828` imágenes con objetos / `2,530` instancias), se evalúan pesos preentrenados estándar (sin ajuste al dominio peruano, donde la clase `pothole` no existe en COCO) y el modelo de referencia arquitectónica **YOLO11s-seg** (`Ultralytics 8.4.x`, 113 capas, 10,067,203 parámetros, `19.59 MiB`, `9.3 ms/img` en Tesla T4). Como referencia exploratoria Transformer se entrenó `RF-DETR-seg-nano` (100 épocas, `128 MiB`, reportado solo en validación EMA).

| Modelo | Box mAP@0.5 | Mask mAP@0.5 | Observaciones |
|---|---|---|---|
| Preentrenado COCO (zero-shot) | `0.000` | `0.000` | Sin clase `pothole` nativa en COCO; justifica el ajuste fino |
| **YOLO11s-seg** (`exp-v11.pt`, 1 seed) | **0.777** | **0.733** | Línea base arquitectónica en el mismo hold-out agrupado (828 img) |
| RF-DETR-seg-nano (validación EMA) | `0.567` | `0.568` | Referencia exploratoria (100 épocas; no evaluado en hold-out 828) |

---

## 5. Mejora sobre la línea base — El Ajuste (CP3 ☑)

> **Presentación interactiva CP3 (11 diapositivas):** `CP3_El_Ajuste_Baches_Peru_AI_Completo.html` (incluye protocolo, gráficos multi-semilla, comparativa frente a línea base, brecha nocturna, análisis de errores, optimización Edge INT8, pipeline v5.1 y contribución frente a artículos de referencia). Detalles adicionales en `docs/experiments.md`.
- **Mejora acordada:** Ajuste fino completo de **YOLO26s-seg** (`Ultralytics 8.4.x`, `960 px`, `batch=27`, `150 épocas`, `mask_ratio=2`, `warmup_bias_lr=0.0`) evaluado en **3 semillas independientes (42, 43 y 44)** para cuantificar estabilidad estocástica, exportación cuantizada **INT8 (YOLO26n-seg, 3.24 MB)** para despliegue móvil Edge, y experimento focalizado de robustez/análisis en el escenario nocturno (120 frames). Detalles en `docs/experiments.md`.

### 5.1 Estrategia de ajuste: Fine-Tuning en Visión vs. RAG + VLM (sin LoRA)
- **Ajuste fino supervisado en visión (sí entrenado):** `YOLO26s-seg` (cabeza `Segment26`, 32 prototipos de máscara, monoclase `0: Pothole`, `960 × 960 px`, `batch=27`, `150 épocas`, `mask_ratio=2`, `warmup_bias_lr=0.0`) entrenado en **3 semillas independientes (42, 43 y 44)** bajo partición agrupada por sesión sin fuga temporal, más variante móvil cuantizada **YOLO26n-seg Full INT8 (`512 px`, 3.25 MB)**.
- **Capa normativa mediante RAG + Qwen-VL (sin LoRA):** no se aplica LoRA sobre el modelo de lenguaje porque los criterios del MTC (Nivel 0 %, Tabla 4-8, Tablas 4.11–4.16, Secciones 410/415) y **CE.010** exigen citas textuales verificables por artículo y página sin riesgo de alucinación ni reentrenamiento ante actualizaciones normativas, además de permitir operación **100 % offline** en zonas rurales/andinas.

### 5.2 Resultados multi-semilla y comparativa frente a línea base (Hold-Out 828 img / 2,530 inst.)

| Modelo / Corrida | Checkpoint | Box mAP@0.5 | Mask mAP@0.5 | Δ vs. línea base (`YOLO11s-seg`) |
|---|---|---|---|---|
| Línea base: `YOLO11s-seg` (1 seed) | `exp-v11.pt` | `0.777` | `0.733` | — |
| `YOLO26s-seg` — Semilla 42 (mejor corrida) | `exp-v3.pt` | **0.796** | **0.768** | `+0.019` Box / `+0.035` Mask |
| `YOLO26s-seg` — Semilla 43 | `exp-s43.pt` | `0.774` | `0.724` | `-0.003` Box / `-0.009` Mask |
| `YOLO26s-seg` — Semilla 44 | `exp-s44.pt` | `0.755` | `0.714` | `-0.022` Box / `-0.019` Mask |
| **`YOLO26s-seg` — Media ± DE (3 semillas)** | **42 / 43 / 44** | **0.775 ± 0.021** | **0.735 ± 0.029** | `-0.002` Box / `+0.002` Mask |
| `YOLO26s-seg` — Test Nocturno (120 frames disjuntos, 3s) | 42 / 43 / 44 | `0.183 ± 0.013` | `0.170 ± 0.007` | **-76.4 %** vs. diurno (Recall ~`0.19–0.23`) |

*Perfil completo de referencia (`YOLO26s-seg` Seed 42 en 828 img / 2,530 inst.):* Precision `0.820` (Box) / `0.812` (Mask), Recall `0.748` / `0.710`, F1 `0.782` / `0.758`, mAP@0.75 `0.555` / `0.446`, mAP@0.5–0.95 `0.519` / `0.440`. Brecha Validación (`0.806`/`0.774`) → Test (`0.796`/`0.768`) de apenas `-1.0` y `-0.6` pp, confirmando control efectivo de fuga temporal y baja dispersión inter-semilla (`±2.1 pp` Box, `±2.9 pp` Mask).

### 5.3 Taxonomía de análisis de errores y contramedidas implementadas

| Tipo de Error | Causa Raíz Detectada | Contramedida de Ingeniería Aplicada |
|---|---|---|
| **Falso negativo (Baja luz / Noche)** | Pérdida de contraste en asfalto oscuro y deslumbramiento por faros (caída de mAP a `0.183` / Recall `0.19–0.23`). | Sensor fotométrico en vivo (`Lum < 60 / 255`) con alerta roja obligatoria en HUD y metadatos de ficha PDF exigiendo reinspección diurna. |
| **Falso positivo (Charcos / Reflejos)** | Asfalto húmedo con reflejos especulares blancos y tapas de buzón. | Detector de reflejo (`Refl > 6.5%`), filtro geométrico de calzada y **auditoría visual VLM (`Qwen-VL`)** con depuración de falsos positivos en 1 toque. |
| **Subdetección en baches distantes** | En pantalla vertical `9:20`, el *letterbox* `512×512` desperdiciaba ~44 % en barras grises y cielo/tablero. | Modo **Enfoque Calzada 1:1** sobre CameraX que concentra los `512×512` px en la banda útil del carril (~2× más nitidez por bache). |
| **Inestabilidad de máscara y duplicados** | Ruido de 1–2 px en máscara `128×128` provocaba saltos (`MEDIA ↔ ALTA`) y guardados repetidos del mismo bache. | Filtro morfológico `3×3` + Componente Conexa Principal (LCC) + suavizado Chaikin + **consenso por mediana de 3 cuadros**, bloqueo de medición (`#ID ✓`) y triple barrera anti-duplicados (ID + memoria visual 22 s + GPS `< 3 m`). |

### 5.4 Optimización Edge Android Full INT8 y Pipeline de Producción v5.1

| Versión / Modelo Android | Peso | Resolución / Precisión | Latencia Real | FPS |
|---|---|---|---|---|
| `exps41.tflite` (v3.6) | `65.8 MB` | `640 px` · FP32/w8a32 (`335 GFLOPs`) | `8,213 ms` | `0.1 FPS` |
| `pothole_yolo26n_seg_512_int8.tflite` WebView (v4.1) | `3.25 MB` | `512 px` · Full INT8 (JPEG + Base64) | `~321 ms` | `3.1 FPS` |
| **`pothole_yolo26n_seg_512_int8.tflite` CameraX (v5.1)** | **`3.25 MB` (-95 %)** | **`512 px` · Full INT8 (109 Conv2D + 8 DWConv) · `RGBA_8888` directo** | **`166–190 ms`* (-97.8 %)** | **`5–14 FPS`*** |

*\*166–190 ms en perfil móvil de referencia (57 capturas piloto); 28–72 ms en CPU 4 hilos XNNPACK (`mmap` sin descompresión, `NNAPI` opcional).*

**Pipeline de precisión v5.1 en Android (`baches-peru-android`):**
1. **CameraX 60 FPS:** buffer `RGBA_8888` ping-pong sin copias ni compresión JPEG por cuadro + **Enfoque Calzada 1:1**.
2. **LiteRT Full INT8:** `pothole_yolo26n_seg_512_int8.tflite` con tablas LUT precalculadas y lectura *zero-copy* de prototipos (omite copiar 2.1 MB en cuadros vacíos).
3. **Máscara limpia:** filtro de mayoría `3×3` + Componente Conexa Principal (LCC) + suavizado Chaikin (2 pasadas).
4. **Consenso 3× y bloqueo:** exige `≥ 3` cuadros consecutivos estables (variación de área `≤ 38%`, `fillRatio ≥ 24%`, polígono `≥ 5` vértices) para congelar área/diámetro/severidad (`#ID ✓`) y guardar **una sola vez**.
5. **Métrica y reporte MTC:** homografía **ArUco IPM (2.5 × 5.0 m = 12.5 m²**, diagonales `5.59 m`, zona ciega `1.5 m`, `DICT_4X4_50`) con respaldo monocular marcado con `*`, GPS WGS84, exportación nativa **Excel `.xlsx`** (`Descargas/BachesPeru/`), PDF y auditoría VLM.

---

## 6. Aplicación con LLM/VLM: RAG y/o agentes (CP4)

**Baches Perú Copilot** integra los registros exportados por la app Android *Baches Perú* (o imágenes directas en la interfaz web) con un **Agente LLM/VLM** respaldado por **RAG Normativo (CE.010 + MCV MTC)**:

```text
[App Android "Baches Perú v5.1" (CameraX + YOLO26n-seg INT8 512px, ArUco IPM, Excel/CSV)]
                         │
                         ▼
   usuario (Ingeniero Vial) → app/ (Streamlit / Gradio) o Copiloto embebido Android
                         │
                         ├─► Inferencia CV (YOLO26s-seg / YOLO26n-seg INT8) → A_px, A_rel, máscara
                         │
                         ▼
              Orquestador Agente (LLM/VLM — Qwen-VL / Gemini / Offline RAG)
                ├──► Recuperador Híbrido RAG (Coseno + BM25, top-k=5)
                │      └─► Corpus Normativo Oficial (CE.010, MCV MTC, EG-2013, PCI)
                └──► Herramientas Pydantic (solo lectura):
                       1. parse_baches_csv()
                       2. analyze_visual_context()   # alerta noche/lluvia/charcos
                       3. query_mtc_normativa()
                       4. build_inspection_report()
                         │
                         ▼
   [Ficha Técnica de Inspección Vial con citas CE.010/MTC + Priorización GPS + Firma HITL]
```

- **Chunking y recuperación:** Fragmentación jerárquica por sección normativa (`600 tokens`, solapamiento `100 tokens`) preservando metadatos de documento, capítulo, artículo/tabla y página; búsqueda híbrida densa + léxica BM25 (`top-k=5`), con modo **100 % offline** embebido en el APK.
- **Control humano (HITL):** El agente opera en modo solo lectura/generación de borrador técnico, añade advertencia obligatoria sobre mediciones monoculares no calibradas (`*`) y exige verificación física y refrendo de un **Ingeniero Civil Colegiado (CE.010 Art. 1.6)**.

---

## 7. Resultados, riesgos y limitaciones (Final)

- **Hallazgos principales:** El protocolo de partición agrupada controla eficazmente la fuga temporal (brecha Val→Test ≤ 1.0 pp). La variabilidad inter-semilla alcanza 4.1 pp en Box mAP@0.5 (`0.796` a `0.755`), confirmando la importancia de reportar media ± DE (`0.775 ± 0.021` Box / `0.735 ± 0.029` Mask). En el borde, `YOLO26n-seg INT8` (`3.25 MB`) con CameraX nativo reduce el peso en `95 %` y la latencia en `>97 %` (`166–190 ms` en perfil móvil; ~`5 FPS` en Honor X8c 5G y Samsung A32 5G), logrando medición bloqueada y guardado único sin duplicados.
- **Análisis de errores:** La precisión supera al recall (`0.820` vs. `0.748`); predominan falsos negativos en baches lejanos o de bajo contraste y falsos positivos residuales en charcos especulares o lluvia sobre el parabrisas (mitigados con Enfoque Calzada 1:1, filtros morfológicos y auditoría VLM). En los 120 fotogramas nocturnos inéditos el recall colapsa (~`0.19–0.23`, mAP `0.183`), por lo que la app emite alerta fotométrica obligatoria (`Lum < 60`) y limita el inventario oficial a horario diurno.
- **Limitaciones:** `YOLO11s-seg` evaluado en una semilla; `RF-DETR-seg-nano` solo en validación EMA; sin calibración **ArUco IPM** activa, las longitudes/áreas (`MONOCULAR_GROUND_PLANE_V1`) son estimaciones preliminares marcadas con `*` y no sustituyen mediciones topográficas certificadas.
- **Riesgos éticos y seguridad:**
  - *Privacidad:* Difuminado de rostros y placas (**Ley N.° 29733**).
  - *Alucinaciones normativas:* Mitigadas con RAG citado (sin LoRA en normativa), temperatura baja (`0.1–0.2`) y refrendo profesional obligatorio (**CE.010 Art. 1.6**).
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

- *Aplicación móvil Android nativa (v5.1 CameraX + YOLO26n 512 INT8 + ArUco IPM + Excel `.xlsx`):* [github.com/yzquierdo1802-cpu/pothole_android_yolo26n](https://github.com/yzquierdo1802-cpu/pothole_android_yolo26n).
- *Presentación interactiva CP3:* abrir `CP3_El_Ajuste_Baches_Peru_AI_Completo.html` en cualquier navegador web (100 % offline; tecla `F` para pantalla completa, botón `🖨️ PDF` para exportar).

---

## 9. Informe final (Final)

- **Título oficial del artículo:** *Segmentación de Instancias INT8 en el Borde con Homografía ArUco y Auditoría RAG-VLM para Inventario de Baches*
- **English Title:** *Edge INT8 Instance Segmentation with ArUco Homography and Normative RAG-VLM for Automated Pothole Inventory*
- Proyecto en Overleaf (enlace de lectura): `https://www.overleaf.com/read/<pendiente-entrega-final>`
- PDF: `docs/report/final-report.pdf`

---

## 10. Créditos y licencias

| Recurso / Componente | Origen | Licencia | Contribución del Grupo |
|---|---|---|---|
| **Ultralytics YOLO26 / YOLO11** | Ultralytics 8.4.x | AGPL-3.0 | Ajuste fino multiesemilla (42/43/44), evaluación sin fuga y cuantización Full INT8 |
| **TensorFlow Lite (LiteRT) / Android CameraX** | Google | Apache-2.0 | App nativa *Baches Perú v5.1* (CameraX `RGBA_8888`, `PotholeTracker`, ArUco IPM, Excel `.xlsx`, GPS) |
| **Segment Anything Model (SAM) / Roboflow** | Meta AI / Roboflow | Apache-2.0 | Captura en Costa/Sierra/Selva, limpieza `SSIM`, anonimización y etiquetado |
| **LLM/VLM y Embeddings (`Qwen-VL` / `Gemini` / `bge-m3`)** | Alibaba / Google / Hugging Face | API / Apache-2.0 / MIT | Corpus RAG CE.010 + MCV MTC, herramientas Pydantic, auditoría VLM y tests de seguridad |
| **Corpus `potholes peru 2026` (hold-out + noche)** | Desarrollo propio del grupo | Acceso abierto académico (Zenodo) | Recolección, curación, partición agrupada 80/10/10 y publicación abierta |

---

## 11. Bitácora de entregas

| Entrega | Estado | PR | Tag | Fecha |
|---|---|---|---|---|
| CP1 | ☑ Completado | `#<n>` | `cp1` | 04/12/2026 |
| CP2 | ☑ Completado | `#<n>` | `cp2` | 11/12/2026 |
| CP3 | ☑ Completado | `#<n>` | `cp3` | 25/12/2026 *(ajuste multi-semilla, análisis de errores y Edge v5.1)* |
| CP4 | ☐ Pendiente | `#<n>` | `cp4` | 01/01/2027 |
| Final | ☐ Pendiente | `#<n>` | `final` | 09/01/2027 |
