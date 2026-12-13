# Datos y Corpus Normativo — Baches Perú AI

Este proyecto mantiene estrictamente separados los tres repositorios de información exigidos:

## 1. Conjunto de Datos de Visión Computacional (`potholes peru 2026`)
- **Volumen total:** 12,443 imágenes (8,278 con baches / 24,672 polígonos; 4,164 negativas) capturadas desde parabrisas en Costa, Sierra y Selva del Perú.
- **Partición agrupada sin fuga:** 80/10/10 por sesión de captura (`9,953 / 1,244 / 1,245`), evaluación oficial en `828` imágenes con objetos (`2,530` instancias) + `120` fotogramas nocturnos disjuntos.
- **Privacidad:** Anonimización de rostros y placas conforme a la Ley N.° 29733.
- **Descarga pública (Hold-out y Test Nocturno):**
  - Zenodo: `doi:10.5281/zenodo.23028710`
  - GitHub: `https://github.com/BenavidezYzquierdoSanchez/data_pothole`

## 2. Corpus Normativo del RAG (`data/normativa/`)
- `normativa_vial_peru.json`: Base estructurada pre-indexada con citas exactas de:
  1. **Norma Técnica de Edificación CE.010 Pavimentos Urbanos** (D.S. N.° 010-2010-VIVIENDA).
  2. **Manual de Carreteras: Mantenimiento o Conservación Vial — MCV** (MTC, R.D. N.° 08-2014-MTC/14 e incorporación Parte IV R.D. N.° 05-2016-MTC/14).
- También puede colocar ambos PDFs oficiales en `data/normativa/pdfs/` o cargarlos directamente desde la pestaña **Copiloto Normativo RAG** de Streamlit para re-indexación dinámica.

## 3. Datos Operativos de Muestra (`data/samples/`)
- `baches_peru_piloto_57.csv`: Sesión piloto representativa de 57 registros (35 Baja, 17 Media, 5 Alta, latencias de 166–190 ms e incluyendo registros con GPS apagado) compatible con la exportación CSV de la app Android *Baches Perú*.
