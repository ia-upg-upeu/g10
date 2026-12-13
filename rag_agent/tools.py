"""Herramientas tipadas con Pydantic del Agente Baches Perú Copilot."""
from __future__ import annotations
import math
from typing import List, Tuple, Optional, Dict, Any
import pandas as pd
import numpy as np

from .schemas import (
    PotholeRecord,
    TelemetrySummary,
    MTCSectionAssessment,
    NormativeChunk,
)
from .security import scan_for_prompt_injection
from .retriever import HybridNormativeRetriever


def evaluate_mtc_section_condition(
    total_baches: int,
    tramo_longitud_m: float = 200.0,
    otros_deterioros_puntaje: float = 0.0,
) -> MTCSectionAssessment:
    """
    Aplica estrictamente las Tablas 4.11, 4.13, 4.14, 4.15 y 4.16 del Manual de Carreteras:
    Mantenimiento o Conservación Vial (MTC, R.D. N.° 08-2014-MTC/14, pp. 103-106)
    para secciones de 200 m en pavimento flexible.
    """
    longitud = max(float(tramo_longitud_m), 1.0)
    baches_200m = round((total_baches / longitud) * 200.0, 2)

    if total_baches == 0:
        densidad = "SIN_FALLAS"
        puntaje_baches = 0.0
    elif baches_200m < 4:
        densidad = "LEVE (<4)"
        # Escala Tabla 4.13: >0 y <20
        puntaje_baches = round(min(19.0, max(5.0, baches_200m * 5.0)), 1)
    elif baches_200m <= 10:
        densidad = "MODERADO (4-10)"
        # Escala Tabla 4.13: >=20 y <100
        puntaje_baches = round(20.0 + ((baches_200m - 4.0) / 6.0) * 75.0, 1)
    else:
        densidad = "SEVERO (>10)"
        # Escala Tabla 4.13: 100 puntos
        puntaje_baches = 100.0

    suma_puntaje = min(1000.0, puntaje_baches + max(0.0, float(otros_deterioros_puntaje)))
    calificacion = round(1000.0 - suma_puntaje, 1)

    if calificacion > 800:
        condicion = "BUENO (>800)"
        conservacion = "Conservación Rutinaria (Sección 410 Parchado Superficial / Sección 415 Parchado Profundo — MCV MTC)"
    elif calificacion > 300:
        condicion = "REGULAR (300-800)"
        conservacion = "Conservación Periódica (Sellos/Recapeo Sec. 455–465 + Parchado previo Sec. 410/415 — MCV MTC)"
    else:
        condicion = "MALO (<=300)"
        conservacion = "Rehabilitación o Reconstrucción Estructural (EMS + DP refrendado según Norma CE.010 Cap. 1 y 4)"

    return MTCSectionAssessment(
        tramo_longitud_m=longitud,
        total_baches=total_baches,
        baches_por_200m=baches_200m,
        densidad_clase_mtc=densidad,  # type: ignore[arg-type]
        puntaje_descuento_baches=puntaje_baches,
        calificacion_estimada_1000=calificacion,
        condicion_preliminar=condicion,  # type: ignore[arg-type]
        conservacion_sugerida=conservacion,
        incumple_nivel_servicio_0pct=(total_baches > 0),
    )


def parse_baches_csv(
    df: pd.DataFrame,
    tramo_longitud_m: float = 1000.0,
) -> Tuple[List[PotholeRecord], TelemetrySummary]:
    """Tool 1: Valida registros de campo con Pydantic, escanea prompt injection y calcula métricas MTC."""
    records: List[PotholeRecord] = []
    security_alerts: List[str] = []

    def _opt_float(val: Any) -> Optional[float]:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return None
        s = str(val).strip()
        if not s or s.lower() in ("nan", "none", "null", "na"):
            return None
        try:
            return float(s)
        except ValueError:
            return None

    for idx, row in df.iterrows():
        raw_obs = str(row.get("observaciones", "") or "")
        raw_via = str(row.get("via_tramo", "Tramo no especificado") or "Tramo no especificado")

        scan_obs = scan_for_prompt_injection(raw_obs)
        scan_via = scan_for_prompt_injection(raw_via)
        if not scan_obs.is_safe:
            security_alerts.append(
                f"Fila {idx + 1} (observaciones): bloqueo guardrail por patrones {scan_obs.detected_patterns}"
            )
        if not scan_via.is_safe:
            security_alerts.append(
                f"Fila {idx + 1} (via_tramo): bloqueo guardrail por patrones {scan_via.detected_patterns}"
            )

        rec = PotholeRecord(
            id_reporte=str(row.get("id_reporte", f"BP-{idx + 1:03d}")),
            track_id=str(row.get("track_id")) if pd.notna(row.get("track_id")) else None,
            timestamp=str(row.get("timestamp")) if pd.notna(row.get("timestamp")) else None,
            via_tramo=scan_via.sanitized_text,
            region=str(row.get("region", "Costa") or "Costa"),
            tipo_via=str(row.get("tipo_via", "Colectora") or "Colectora"),
            lat=_opt_float(row.get("lat")),
            lon=_opt_float(row.get("lon")),
            gps_precision_m=_opt_float(row.get("gps_precision_m")),
            confianza=_opt_float(row.get("confianza")) or 0.5,
            severidad_visual=row.get("severidad_visual", "MEDIA"),
            area_px=int(_opt_float(row.get("area_px")) or 0),
            area_rel_pct=_opt_float(row.get("area_rel_pct")) or 0.0,
            area_monocular_m2_est=_opt_float(row.get("area_monocular_m2_est")),
            diametro_monocular_m_est=_opt_float(row.get("diametro_monocular_m_est")),
            distancia_m_est=_opt_float(row.get("distancia_m_est")),
            monocular_valido=str(row.get("monocular_valido", "True")).strip().lower() not in ("false", "0", "no"),
            inferencia_ms=_opt_float(row.get("inferencia_ms")),
            ciclo_total_ms=_opt_float(row.get("ciclo_total_ms")),
            condicion_captura=str(row.get("condicion_captura", "Diurno despejado") or "Diurno despejado"),
            luminancia_media=_opt_float(row.get("luminancia_media")),
            observaciones=scan_obs.sanitized_text,
        )
        records.append(rec)

    sev_counts = {"ALTA": 0, "MEDIA": 0, "BAJA": 0}
    con_gps = 0
    baja_luz = 0
    lluvia = 0
    mono_inv = 0
    confs = []
    inf_times = []
    tramos = set()
    regiones = set()

    for r in records:
        sev_counts[r.severidad_visual] = sev_counts.get(r.severidad_visual, 0) + 1
        if r.lat is not None and r.lon is not None:
            con_gps += 1
        if (r.luminancia_media is not None and r.luminancia_media < 60.0) or ("noche" in r.condicion_captura.lower()):
            baja_luz += 1
        if "lluvia" in r.condicion_captura.lower() or "charco" in r.observaciones.lower():
            lluvia += 1
        if not r.monocular_valido:
            mono_inv += 1
        confs.append(r.confianza)
        if r.inferencia_ms is not None:
            inf_times.append(r.inferencia_ms)
        tramos.add(r.via_tramo)
        regiones.add(r.region)

    mtc_eval = evaluate_mtc_section_condition(len(records), tramo_longitud_m=tramo_longitud_m)

    summary = TelemetrySummary(
        total_registros=len(records),
        conteo_severidad=sev_counts,
        registros_con_gps=con_gps,
        registros_sin_gps=len(records) - con_gps,
        registros_baja_iluminacion=baja_luz,
        registros_lluvia_reflejo=lluvia,
        registros_monocular_invalido=mono_inv,
        confianza_media=round(float(np.mean(confs)), 3) if confs else 0.0,
        latencia_inferencia_media_ms=round(float(np.mean(inf_times)), 1) if inf_times else None,
        tramos_afectados=sorted(tramos),
        regiones=sorted(regiones),
        evaluacion_mtc=mtc_eval,
        alertas_seguridad_datos=security_alerts,
    )
    return records, summary


def query_mtc_normativa(
    retriever: HybridNormativeRetriever,
    query: str,
    top_k: int = 5,
) -> List[NormativeChunk]:
    """Tool 3: Recuperación híbrida RAG sobre CE.010 Pavimentos Urbanos y Manual MCV MTC."""
    return retriever.retrieve(query=query, top_k=top_k)


def build_deterministic_report_markdown(
    summary: TelemetrySummary,
    records: List[PotholeRecord],
    chunks: List[NormativeChunk],
    municipio_cliente: str = "Municipalidad Provincial (Subgerencia de Infraestructura Vial)",
) -> str:
    """Tool 4 (Respaldo Offline Certificado): Ensambla la Ficha Técnica con citas exactas CE.010 y MCV MTC."""
    mtc = summary.evaluacion_mtc
    top_priority = sorted(
        records,
        key=lambda r: ({"ALTA": 3, "MEDIA": 2, "BAJA": 1}[r.severidad_visual], r.area_rel_pct, r.confianza),
        reverse=True,
    )[:10]

    lines = [
        f"# FICHA TÉCNICA PRELIMINAR DE INSPECCIÓN Y PRIORIZACIÓN VIAL",
        f"**Entidad / Cliente:** {municipio_cliente}  ",
        f"**Sistema:** Baches Perú AI (YOLO26-seg + Agente Normativo RAG CE.010 / MCV MTC)  ",
        f"**Estado de Validación:** BORRADOR ASISTIDO POR IA — REQUIERE REFRENDO DE INGENIERO CIVIL COLEGIADO (CE.010 Art. 1.6)",
        "",
        "---",
        "## 1. Resumen Ejecutivo de Auscultación",
        f"Se analizaron **{summary.total_registros} registros de baches** distribuidos en **{len(summary.tramos_afectados)} tramo(s)** "
        f"({', '.join(summary.regiones)}), con una confianza media del detector de **{summary.confianza_media:.3f}**.",
        f"- **Distribución de severidad visual:** Alta: **{summary.conteo_severidad['ALTA']}** | Media: **{summary.conteo_severidad['MEDIA']}** | Baja: **{summary.conteo_severidad['BAJA']}**.",
        f"- **Cobertura GPS WGS84:** {summary.registros_con_gps} georreferenciados / {summary.registros_sin_gps} sin coordenada (requieren ubicación en gabinete según MCV MTC Sec. 4.1).",
        f"- **Incumplimiento de Nivel de Servicio (MCV MTC Cap. 3, Cuadros 3.a/3.b):** **{'SÍ (0% de baches admisible)' if mtc.incumple_nivel_servicio_0pct else 'NO'}**.",
        "",
        "## 2. Calificación Normativa de Tramo (MCV MTC Sec. 4.4.3 — Secciones de 200 m)",
        f"| Parámetro Normativo | Valor Evaluado | Referencia Oficial |",
        f"|---|---|---|",
        f"| Longitud de tramo evaluado | {mtc.tramo_longitud_m:.0f} m | MCV MTC Sec. 4.4.3 (p. 102) |",
        f"| Densidad equivalente (baches / 200 m) | **{mtc.baches_por_200m:.2f}** → **{mtc.densidad_clase_mtc}** | MCV MTC Tabla 4.11 (p. 103) |",
        f"| Descuento por baches (Código 7) | -{mtc.puntaje_descuento_baches:.1f} pts | MCV MTC Tabla 4.13 (p. 105) |",
        f"| Calificación Preliminar (1000 - Suma) | **{mtc.calificacion_estimada_1000:.1f} / 1000** → **{mtc.condicion_preliminar}** | MCV MTC Tablas 4.14–4.15 (p. 106) |",
        f"| Intervención Recomendada | {mtc.conservacion_sugerida} | MCV MTC Tabla 4.16 y Cap. 400 |",
        "",
        "## 3. Matriz de Priorización (Top Incidencias Críticas)",
        "| Prioridad | ID | Tramo / Vía | Tipo Vía | Severidad | Confianza | Área Rel. (%) | Diám. Est.* (m) | GPS (Lat, Lon) | Partida Sugerida (MCV / CE.010) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for rank, r in enumerate(top_priority, start=1):
        gps_str = f"{r.lat:.5f}, {r.lon:.5f}" if (r.lat is not None and r.lon is not None) else "Sin GPS"
        diam_str = f"{r.diametro_monocular_m_est:.2f}*" if (r.diametro_monocular_m_est is not None and r.monocular_valido) else "Inválida*"
        if r.severidad_visual == "ALTA":
            partida = "Sec. 415 Parchado Profundo / CE.010 Cap. 5"
        elif r.severidad_visual == "MEDIA":
            partida = "Sec. 410 Parchado Superficial (MAC)"
        else:
            partida = "Sec. 410 Bacheo Preventivo / Monitoreo"
        lines.append(
            f"| P{rank} | {r.id_reporte} | {r.via_tramo[:34]} | {r.tipo_via} | **{r.severidad_visual}** | "
            f"{r.confianza:.2f} | {r.area_rel_pct:.2f}% | {diam_str} | {gps_str} | {partida} |"
        )

    lines.extend([
        "",
        "## 4. Especificaciones Técnicas de Ejecución y Control de Calidad",
        "1. **Seguridad y Tránsito Temporal:** Antes de intervenir, señalizar la zona de trabajo y vías alternas (*MCV MTC Sección 103*; *Norma CE.010 Art. 5.3.1*).",
        "2. **Corte y Saneo:** Ejecutar cortes geométricos regulares con ángulos rectos y bordes perpendiculares usando **disco diamantado** (*Norma CE.010 Art. 5.3.2*). En baches profundos con falla de base, reponer base granular con CBR ≥ 80% (vías locales/colectoras) o ≥ 100% (arteriales/expresas) compactada al 100% Proctor Modificado (*CE.010 Tablas 7 y 30; MCV MTC Sec. 415*).",
        "3. **Reposición de Carpeta Asfáltica:** Emplear preferentemente **mezcla asfáltica en caliente (MAC)**, o mezcla en frío con asfalto emulsificado cuando el expediente lo autorice, respetando espesores mínimos de **50 mm (locales), 60 mm (colectoras), 70 mm (arteriales) y 80 mm (expresas)** (*Norma CE.010 Tabla 30 y Art. 5.6.2; MCV MTC Sec. 410*).",
        "4. **Control de Calidad del Bacheo Terminado:** Verificar compactación ($D_m \ge 0.98\,D_e$), enrasado total sin depresiones ni sobreelevaciones y **lisura máxima de 10 mm en bacheos** (5 mm en rodadura nueva) con regla de 3 metros (*Norma CE.010 Art. 3.5.4 y 5.6.3; MTC E-1001*).",
        "",
        "## 5. Alertas Técnicas, Limitaciones y Uso Responsable",
        "- **Calibración Monocular (*):** Todas las áreas en $m^2$ y diámetros en metros marcados con asterisco provienen de `MONOCULAR_GROUND_PLANE_V1` y constituyen **estimaciones visuales preliminares**, NO mediciones topográficas certificadas. Antes de elaborar metrados o presupuestos definitivos se requiere verificación física en campo.",
        f"- **Incidencias con medición monocular marcada inválida:** {summary.registros_monocular_invalido}.",
        f"- **Incidencias en baja iluminación / noche:** {summary.registros_baja_iluminacion} (recordatorio: en dominio nocturno el detector YOLO26s-seg cae a 0.183 mAP@0.5; repetir recorrido en horario diurno si hubo captura nocturna).",
        f"- **Incidencias con lluvia / reflejos en calzada:** {summary.registros_lluvia_reflejo} (verificar manualmente contra posibles falsos positivos por charcos).",
        "- **Privacidad (Ley N.° 29733):** Las evidencias fotográficas deben mantenerse con rostros y placas vehiculares difuminados.",
    ])

    if summary.alertas_seguridad_datos:
        lines.append(f"- **Seguridad de Datos (Guardrails):** Se neutralizaron **{len(summary.alertas_seguridad_datos)}** intentos sospechosos de manipulación en campos de texto del CSV.")

    lines.extend([
        "",
        "## 6. Fuentes Normativas Recuperadas por el Motor RAG",
    ])
    for c in chunks:
        lines.append(f"- {c.citation} *(relevancia híbrida: {c.score:.2f})*")

    lines.extend([
        "",
        "---",
        "## 7. Control Humano Obligatorio (Human-in-the-Loop — CE.010 Art. 1.6)",
        "- [ ] Verificación visual de evidencias críticas y descarte de falsos positivos (charcos/sombras).",
        "- [ ] Verificación métrica de campo (diámetro y profundidad real con regla/flexómetro).",
        "- [ ] Aprobación de partidas presupuestales y programación de cuadrillas municipales.",
        "",
        "**Profesional Responsable (Ingeniero Civil Colegiado — CIP):** ___________________________  **Fecha:** ____/____/2026",
    ])
    return "\n".join(lines)
