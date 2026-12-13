"""Exportador oficial de Ficha Técnica de Inventario y Evaluación de Baches (Plantilla MTC - Perú) en PDF y HTML."""
from __future__ import annotations

import base64
import html
import io
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .schemas import InspectionReportOutput, PotholeRecord, TelemetrySummary

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOGO_PATH = PROJECT_ROOT / "assets" / "logo_municipalidad_lima.png"

# Paleta EXACTA de Ficha_Tecnica_Baches_Peru_MTC.pdf (no modificar)
HEX_PRIMARY = "#1E3A8A"      # Azul institucional MTC / encabezados de sección
HEX_TH_BG = "#DBEAFE"        # Azul claro encabezado Tabla B
HEX_LABEL_BG = "#F3F4F6"     # Gris claro celdas etiqueta, logo y totales
HEX_META_BG = "#F8FAFC"      # Gris muy claro cuadro código/fecha/hoja
HEX_PHOTO_BG = "#F9FAFB"     # Fondo recuadros fotográficos
HEX_BORDER = "#9CA3AF"       # Bordes de tabla y marcos punteados
HEX_TEXT_DARK = "#111827"    # Texto principal
HEX_TEXT_LBL = "#1F2937"     # Etiquetas negrita
HEX_TEXT_CHK = "#374151"     # Casillas y líneas de firma
HEX_TEXT_NOTE = "#4B5563"    # Notas al pie de tabla
HEX_TEXT_FOOT = "#555555"    # Pie de página
HEX_TEXT_MUTED = "#6B7280"   # Texto placeholder fotográfico


# ---------------------------------------------------------
# UTILIDADES GEODÉSICAS (WGS84 -> UTM PERÚ) Y NORMALIZACIÓN
# ---------------------------------------------------------
def wgs84_to_utm(lat: float, lon: float) -> Tuple[float, float, int, str]:
    """Convierte coordenadas geográficas WGS84 (lat, lon) a UTM (Este, Norte, Zona, Hemisferio)."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    k0 = 0.9996
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)

    zone = int((lon + 180.0) / 6.0) + 1
    lon0 = math.radians((zone - 1) * 6.0 - 180.0 + 3.0)
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)

    sin_lat = math.sin(lat_r)
    cos_lat = math.cos(lat_r)
    tan_lat = math.tan(lat_r)

    N = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    T = tan_lat * tan_lat
    C = ep2 * cos_lat * cos_lat
    A = cos_lat * (lon_r - lon0)

    M = a * (
        (1.0 - e2 / 4.0 - 3.0 * e2 * e2 / 64.0 - 5.0 * e2 ** 3 / 256.0) * lat_r
        - (3.0 * e2 / 8.0 + 3.0 * e2 * e2 / 32.0 + 45.0 * e2 ** 3 / 1024.0) * math.sin(2.0 * lat_r)
        + (15.0 * e2 * e2 / 256.0 + 45.0 * e2 ** 3 / 1024.0) * math.sin(4.0 * lat_r)
        - (35.0 * e2 ** 3 / 3072.0) * math.sin(6.0 * lat_r)
    )

    easting = 500000.0 + k0 * N * (
        A
        + (1.0 - T + C) * (A ** 3) / 6.0
        + (5.0 - 18.0 * T + T * T + 72.0 * C - 58.0 * ep2) * (A ** 5) / 120.0
    )
    northing = k0 * (
        M
        + N * tan_lat * (
            (A * A) / 2.0
            + (5.0 - T + 9.0 * C + 4.0 * C * C) * (A ** 4) / 24.0
            + (61.0 - 58.0 * T + T * T + 600.0 * C - 330.0 * ep2) * (A ** 6) / 720.0
        )
    )
    hemi = "S" if lat < 0 else "N"
    if lat < 0:
        northing += 10000000.0
    return round(easting, 1), round(northing, 1), zone, hemi


def _load_logo_bytes(logo_bytes: Optional[bytes] = None) -> Optional[bytes]:
    if logo_bytes:
        return logo_bytes
    if DEFAULT_LOGO_PATH.is_file():
        return DEFAULT_LOGO_PATH.read_bytes()
    return None


def _derive_mtc_sheet_data(
    report: InspectionReportOutput,
    summary: Optional[TelemetrySummary] = None,
    records: Optional[List[PotholeRecord]] = None,
    municipio_cliente: Optional[str] = None,
    meta_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deriva todos los campos de las Secciones A–E desde telemetría + overrides del usuario."""
    ov = dict(meta_overrides or {})
    recs = list(records or [])
    now = datetime.now()

    entidad = (
        ov.get("entidad")
        or municipio_cliente
        or report.titulo.replace("Ficha Técnica de Inspección Vial — ", "").strip()
        or "Municipalidad Metropolitana de Lima — Subgerencia de Infraestructura Vial"
    )
    codigo_ficha = ov.get("codigo_ficha") or f"FT-BACH-{now.strftime('%Y%m%d-%H%M')}"
    fecha_str = ov.get("fecha") or now.strftime("%d / %m / %Y")
    version_str = ov.get("version") or "01 - Campo"
    codigo_sinac = ov.get("codigo_sinac") or "URB-LIMA-01"

    # Tramo principal
    if ov.get("nombre_tramo"):
        nombre_tramo = ov["nombre_tramo"]
    elif summary and summary.tramos_afectados:
        nombre_tramo = " / ".join(summary.tramos_afectados[:2])
        if len(summary.tramos_afectados) > 2:
            nombre_tramo += f" (+{len(summary.tramos_afectados) - 2} tramos)"
    elif recs:
        nombre_tramo = recs[0].via_tramo
    else:
        nombre_tramo = "Tramo Vial Evaluado"

    dpto = ov.get("dpto", "Lima")
    prov = ov.get("prov", "Lima")
    dist = ov.get("dist", "Lima Metropolitana")

    # Coordenadas UTM Inicio y Fin desde GPS WGS84 válido
    gps_recs = [r for r in recs if r.lat is not None and r.lon is not None]
    utm_ini_e = ov.get("utm_ini_e", "")
    utm_ini_n = ov.get("utm_ini_n", "")
    utm_fin_e = ov.get("utm_fin_e", "")
    utm_fin_n = ov.get("utm_fin_n", "")
    if gps_recs and not (utm_ini_e and utm_ini_n):
        e0, n0, z0, h0 = wgs84_to_utm(gps_recs[0].lat, gps_recs[0].lon)  # type: ignore[arg-type]
        utm_ini_e = f"{e0:.1f} ({z0}{h0})"
        utm_ini_n = f"{n0:.1f}"
    if gps_recs and not (utm_fin_e and utm_fin_n):
        e1, n1, z1, h1 = wgs84_to_utm(gps_recs[-1].lat, gps_recs[-1].lon)  # type: ignore[arg-type]
        utm_fin_e = f"{e1:.1f} ({z1}{h1})"
        utm_fin_n = f"{n1:.1f}"

    tramo_len_m = float(
        ov.get("longitud_tramo_m")
        or (summary.evaluacion_mtc.tramo_longitud_m if summary else 1000.0)
    )
    km_end = int(tramo_len_m // 1000)
    m_end = int(round(tramo_len_m % 1000))
    progresiva_eval = ov.get("progresiva_evaluada") or f"Del Km 000+000 al Km {km_end:03d}+{m_end:03d}"

    clasificacion_via = ov.get("clasificacion_via") or "Vía Urbana (Av. / Jr. / Calle)"
    tipo_superficie = ov.get("tipo_superficie") or "Pavimento Flexible (Asfalto)"
    ancho_calzada = str(ov.get("ancho_calzada") or "7.20")
    num_carriles = str(ov.get("num_carriles") or "2")

    # Condición climática inferida si no viene en overrides
    if ov.get("condicion_climatica"):
        condicion_climatica = ov["condicion_climatica"]
    elif summary and summary.registros_lluvia_reflejo > 0:
        condicion_climatica = "Húmedo"
    else:
        condicion_climatica = "Seco"

    # Top 12 incidencias para Tabla B (orden prioritario: ALTA > MEDIA > BAJA, luego área)
    sev_rank = {"ALTA": 3, "MEDIA": 2, "BAJA": 1}
    sorted_recs = sorted(
        recs,
        key=lambda r: (sev_rank.get(r.severidad_visual, 1), r.area_rel_pct, r.confianza),
        reverse=True,
    )[:12]

    table_b_rows: List[Dict[str, Any]] = []
    total_area = 0.0
    total_vol = 0.0

    for idx in range(12):
        num_str = f"{idx + 1:02d}"
        if idx < len(sorted_recs):
            r = sorted_recs[idx]
            sev = r.severidad_visual
            sev_code = "A" if sev == "ALTA" else ("M" if sev == "MEDIA" else "B")

            # Largo L, Ancho A, Profundidad P coherentes con criterio MTC y estimación monocular
            if r.area_monocular_m2_est and r.diametro_monocular_m_est and r.monocular_valido:
                largo = round(max(0.18, r.diametro_monocular_m_est * 1.12), 2)
                ancho = round(max(0.15, r.area_monocular_m2_est / largo), 2)
            else:
                # Estimación proporcional al área relativa en imagen
                est_area = max(0.06, round(r.area_rel_pct * 0.22, 2))
                largo = round(math.sqrt(est_area * 1.25), 2)
                ancho = round(est_area / max(largo, 0.10), 2)

            prof = 0.07 if sev_code == "A" else (0.04 if sev_code == "M" else 0.02)
            area_m2 = round(largo * ancho, 2)
            vol_m3 = round(area_m2 * prof, 3)
            total_area += area_m2
            total_vol += vol_m3

            # Causa probable MTC (F1–F4)
            cond_low = f"{r.condicion_captura} {r.observaciones}".lower()
            if "lluv" in cond_low or "húmed" in cond_low or "charco" in cond_low:
                causa = "F2"
            elif sev_code == "A" and r.tipo_via in ("Arterial", "Expresa"):
                causa = "F4"
            elif sev_code in ("A", "M"):
                causa = "F1"
            else:
                causa = "F3"

            ubic_cycle = ["Der", "Izq", "Eje"]
            ubic = ubic_cycle[idx % 3]

            # Dirección corta + ID
            tramo_short = (r.via_tramo or "Tramo").split("—")[0].strip()[:22]
            dir_txt = f"{r.id_reporte} · {tramo_short}"

            table_b_rows.append({
                "num": num_str,
                "prog_dir": dir_txt,
                "ubicacion": ubic,
                "largo": f"{largo:.2f}",
                "ancho": f"{ancho:.2f}",
                "prof": f"{prof:.2f}",
                "area": f"{area_m2:.2f}",
                "vol": f"{vol_m3:.3f}",
                "sev": sev_code,
                "causa": causa,
            })
        else:
            table_b_rows.append({
                "num": num_str,
                "prog_dir": "",
                "ubicacion": "",
                "largo": "",
                "ancho": "",
                "prof": "",
                "area": "",
                "vol": "",
                "sev": "",
                "causa": "",
            })

    has_alta = any(r.severidad_visual == "ALTA" for r in recs) or (summary is not None and summary.conteo_severidad.get("ALTA", 0) > 0)
    default_tipo_bacheo = ["Bacheo Superficial (Carpeta asfáltica)"]
    if has_alta:
        default_tipo_bacheo.append("Bacheo Profundo (Incluye reposición de base granular)")

    tipo_bacheo_sel = ov.get("tipo_bacheo") or default_tipo_bacheo
    material_relleno_sel = ov.get("material_relleno") or ["Mezcla Asfáltica en Caliente (MAC)"]
    fc_concreto = str(ov.get("fc_concreto") or "")
    riego_sel = ov.get("riego_imprimacion") or (
        ["Emulsión Asfáltica Catiónica (CSS-1 / CSS-1h)", "Asfalto Líquido MC-30 (Imprimación)"]
        if has_alta
        else ["Emulsión Asfáltica Catiónica (CSS-1 / CSS-1h)"]
    )
    equipos_sel = ov.get("equipos_requeridos") or [
        "Cortadora de pavimento (disco diamantado)",
        "Compactador vibratorio (plancha / rodillo)",
        "Compresora de aire / Soplador",
        "Volquete / Camión imprimador",
        "Herramientas manuales y señalización vial",
    ]

    # Observaciones concisas para encajar perfectamente en Sección E (Hoja 2)
    if ov.get("observaciones"):
        obs_text = str(ov["observaciones"]).strip()
    elif summary is not None:
        mtc = summary.evaluacion_mtc
        obs_text = (
            f"Auscultación asistida por Baches Perú AI ({summary.total_registros} registros: "
            f"A={summary.conteo_severidad['ALTA']}, M={summary.conteo_severidad['MEDIA']}, B={summary.conteo_severidad['BAJA']}). "
            f"Densidad MCV Tabla 4.11: {mtc.baches_por_200m:.1f} baches/200 m ({mtc.densidad_clase_mtc}); "
            f"Calificación preliminar: {mtc.calificacion_estimada_1000:.0f}/1000 ({mtc.condicion_preliminar}). "
            "Nivel de servicio 0% baches incumplido (MCV Cap. 3). Medidas L/A/P monoculares preliminares: verificar con flexómetro en campo y refrendar por Ingeniero Civil Colegiado (CE.010 Art. 1.6)."
        )
    else:
        obs_text = (
            "Documento técnico preliminar asistido por Baches Perú AI (CE.010 / MCV MTC). "
            "Verificar dimensiones físicas en campo antes del metrado final y refrendar por Ingeniero Civil Colegiado (CE.010 Art. 1.6)."
        )

    return {
        "entidad": entidad,
        "codigo_ficha": codigo_ficha,
        "fecha": fecha_str,
        "version": version_str,
        "codigo_sinac": codigo_sinac,
        "nombre_tramo": nombre_tramo,
        "dpto": dpto,
        "prov": prov,
        "dist": dist,
        "utm_ini_e": utm_ini_e,
        "utm_ini_n": utm_ini_n,
        "utm_fin_e": utm_fin_e,
        "utm_fin_n": utm_fin_n,
        "progresiva_evaluada": progresiva_eval,
        "longitud_tramo_m": f"{tramo_len_m:.0f}",
        "clasificacion_via": clasificacion_via,
        "tipo_superficie": tipo_superficie,
        "ancho_calzada": ancho_calzada,
        "num_carriles": num_carriles,
        "condicion_climatica": condicion_climatica,
        "table_b_rows": table_b_rows,
        "total_area": f"{total_area:.2f}" if sorted_recs else "",
        "total_vol": f"{total_vol:.3f}" if sorted_recs else "",
        "tipo_bacheo": set(tipo_bacheo_sel),
        "material_relleno": set(material_relleno_sel),
        "fc_concreto": fc_concreto,
        "riego_imprimacion": set(riego_sel),
        "equipos_requeridos": set(equipos_sel),
        "observaciones": obs_text,
        "elaborado_nombre": ov.get("elaborado_nombre", ""),
        "elaborado_id": ov.get("elaborado_id", ""),
        "revisado_nombre": ov.get("revisado_nombre", ""),
        "revisado_cip": ov.get("revisado_cip", ""),
        "vb_nombre": ov.get("vb_nombre", ""),
        "vb_cargo": ov.get("vb_cargo", ""),
    }


# ---------------------------------------------------------
# REGISTRO DE FUENTE LIBERATION SANS (EXACTA DE LA PLANTILLA)
# ---------------------------------------------------------
def _register_mtc_fonts() -> Tuple[str, str, str, str]:
    """Registra Liberation Sans (misma familia de la plantilla) o fallback DejaVuSans/Segoe/Arial."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    registered = set(pdfmetrics.getRegisteredFontNames())
    if "MTCSans" in registered:
        return "MTCSans", "MTCSans-Bold", "MTCSans-Italic", "MTCSans-BoldItalic"

    win_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = [
        # 1. Liberation Sans (exacta del PDF original)
        (
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
        ),
        # 2. Windows Arial (métricamente idéntica a Liberation Sans)
        (
            str(win_fonts / "arial.ttf"),
            str(win_fonts / "arialbd.ttf"),
            str(win_fonts / "ariali.ttf"),
            str(win_fonts / "arialbi.ttf"),
        ),
        # 3. Windows Segoe UI
        (
            str(win_fonts / "segoeui.ttf"),
            str(win_fonts / "segoeuib.ttf"),
            str(win_fonts / "segoeuii.ttf"),
            str(win_fonts / "segoeuiz.ttf"),
        ),
        # 4. DejaVuSans (Linux)
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
        ),
    ]

    for reg_p, bold_p, ital_p, bi_p in candidates:
        if Path(reg_p).is_file() and Path(bold_p).is_file():
            try:
                pdfmetrics.registerFont(TTFont("MTCSans", reg_p))
                pdfmetrics.registerFont(TTFont("MTCSans-Bold", bold_p))
                ital_ok = ital_p if Path(ital_p).is_file() else reg_p
                bi_ok = bi_p if Path(bi_p).is_file() else bold_p
                pdfmetrics.registerFont(TTFont("MTCSans-Italic", ital_ok))
                pdfmetrics.registerFont(TTFont("MTCSans-BoldItalic", bi_ok))
                pdfmetrics.registerFontFamily(
                    "MTCSans",
                    normal="MTCSans",
                    bold="MTCSans-Bold",
                    italic="MTCSans-Italic",
                    boldItalic="MTCSans-BoldItalic",
                )
                return "MTCSans", "MTCSans-Bold", "MTCSans-Italic", "MTCSans-BoldItalic"
            except Exception:
                continue

    return "Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Helvetica-BoldOblique"


# ---------------------------------------------------------
# GENERADOR PDF EXACTO (2 PÁGINAS A4, PLANTILLA MTC + LOGO)
# ---------------------------------------------------------
def build_technical_sheet_pdf(
    report: InspectionReportOutput,
    summary: Optional[TelemetrySummary] = None,
    municipio_cliente: Optional[str] = None,
    records: Optional[List[PotholeRecord]] = None,
    meta_overrides: Optional[Dict[str, Any]] = None,
    logo_bytes: Optional[bytes] = None,
    panel_photos: Optional[List[Optional[Dict[str, Any]]]] = None,
) -> bytes:
    """Genera el PDF exacto de 2 hojas basado en Ficha_Tecnica_Baches_Peru_MTC.pdf con logo institucional."""
    from PIL import Image as PILImage
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.platypus import (
        Flowable,
        Image as RLImage,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    f_reg, f_bold, f_ital, f_bi = _register_mtc_fonts()

    # Colores exactos de la plantilla PDF
    C_PRIMARY = colors.HexColor(HEX_PRIMARY)
    C_TH_BG = colors.HexColor(HEX_TH_BG)
    C_LBL_BG = colors.HexColor(HEX_LABEL_BG)
    C_META_BG = colors.HexColor(HEX_META_BG)
    C_PHOTO_BG = colors.HexColor(HEX_PHOTO_BG)
    C_BORDER = colors.HexColor(HEX_BORDER)
    C_TEXT_DARK = colors.HexColor(HEX_TEXT_DARK)
    C_TEXT_LBL = colors.HexColor(HEX_TEXT_LBL)
    C_TEXT_CHK = colors.HexColor(HEX_TEXT_CHK)
    C_TEXT_NOTE = colors.HexColor(HEX_TEXT_NOTE)
    C_TEXT_FOOT = colors.HexColor(HEX_TEXT_FOOT)
    C_TEXT_MUTED = colors.HexColor(HEX_TEXT_MUTED)

    data = _derive_mtc_sheet_data(
        report=report,
        summary=summary,
        records=records,
        municipio_cliente=municipio_cliente,
        meta_overrides=meta_overrides,
    )
    resolved_logo = _load_logo_bytes(logo_bytes)
    photos = list(panel_photos or [])
    while len(photos) < 4:
        photos.append(None)

    # Dimensiones exactas de la plantilla: A4, márgenes 39.7 pt (usable_w = 515.9 pt)
    margin_x = 39.7
    usable_w = A4[0] - 2.0 * margin_x  # ~515.88 pt

    class InlineCheckGroup(Flowable):
        """Dibuja líneas de checkboxes vectoriales idénticas a la plantilla MTC (cuadro 8.2pt borde #374151)."""

        def __init__(self, rows_spec: List[List[Tuple[str, bool]]], width: float, font_size: float = 8.0, line_h: float = 12.2):
            super().__init__()
            self.rows_spec = rows_spec
            self.width = width
            self.font_size = font_size
            self.line_h = line_h
            self.height = max(14.0, len(rows_spec) * line_h + 2.0)

        def draw(self):
            c = self.canv
            c.saveState()
            box_sz = 7.6
            y = self.height - self.line_h + 2.0
            for row_items in self.rows_spec:
                x = 1.0
                for label, checked in row_items:
                    # Cuadro del checkbox
                    c.setStrokeColor(C_TEXT_CHK)
                    c.setLineWidth(0.75)
                    c.setFillColor(colors.white)
                    c.rect(x, y - 0.5, box_sz, box_sz, stroke=1, fill=1)
                    if checked:
                        # Marca de verificación limpia en azul institucional #1E3A8A
                        c.setStrokeColor(C_PRIMARY)
                        c.setLineWidth(1.35)
                        c.line(x + 1.5, y + 3.0, x + 3.2, y + 1.1)
                        c.line(x + 3.2, y + 1.1, x + 6.3, y + 5.7)
                    c.setFont(f_reg, self.font_size)
                    c.setFillColor(C_TEXT_DARK)
                    c.drawString(x + box_sz + 3.5, y + 0.4, label)
                    text_w = c.stringWidth(label, f_reg, self.font_size)
                    x += box_sz + 3.5 + text_w + 13.0
                y -= self.line_h
            c.restoreState()

    class PhotoSlotFlowable(Flowable):
        """Caja fotográfica exacta (247.8 x 93.7 pt) con borde punteado #9CA3AF y fondo #F9FAFB o foto real."""

        def __init__(self, width: float, height: float, slot_num: int, subtitle: str, photo_item: Optional[Dict[str, Any]] = None):
            super().__init__()
            self.width = width
            self.height = height
            self.slot_num = slot_num
            self.subtitle = subtitle
            self.photo_item = photo_item

        def draw(self):
            c = self.canv
            c.saveState()
            c.setFillColor(C_PHOTO_BG)
            c.setStrokeColor(C_BORDER)
            c.setLineWidth(0.8)
            c.setDash(3, 2)
            c.rect(0, 0, self.width, self.height, stroke=1, fill=1)
            c.setDash()

            img_bytes = self.photo_item.get("bytes") if isinstance(self.photo_item, dict) else None
            if img_bytes:
                try:
                    pil_im = PILImage.open(io.BytesIO(img_bytes)).convert("RGB")
                    iw, ih = pil_im.size
                    pad = 3.0
                    max_w = self.width - 2 * pad
                    max_h = self.height - 2 * pad
                    scale = min(max_w / max(iw, 1), max_h / max(ih, 1))
                    dw, dh = iw * scale, ih * scale
                    dx = (self.width - dw) / 2.0
                    dy = (self.height - dh) / 2.0
                    c.drawImage(ImageReader(pil_im), dx, dy, width=dw, height=dh, preserveAspectRatio=True)
                except Exception:
                    img_bytes = None

            if not img_bytes:
                c.setFillColor(C_TEXT_MUTED)
                c.setFont(f_bold, 8.2)
                c.drawCentredString(self.width / 2.0, self.height / 2.0 + 4.0, f"[INSERTAR FOTOGRAFÍA N° {self.slot_num:02d}]")
                c.setFont(f_reg, 7.5)
                c.drawCentredString(self.width / 2.0, self.height / 2.0 - 8.5, self.subtitle)
            c.restoreState()

    class MTCFooterCanvas(rl_canvas.Canvas):
        """Dibuja el pie de página exacto de la plantilla MTC en ambas hojas."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved_states = []

        def showPage(self):
            self._saved_states.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total = len(self._saved_states)
            for st in self._saved_states:
                self.__dict__.update(st)
                self._draw_footer(total)
                super().showPage()
            super().save()

        def _draw_footer(self, total_pages: int):
            self.saveState()
            y_ft = 24.0
            self.setStrokeColor(C_BORDER)
            self.setLineWidth(0.5)
            self.line(margin_x, y_ft + 10.0, A4[0] - margin_x, y_ft + 10.0)
            self.setFont(f_reg, 7.6)
            self.setFillColor(C_TEXT_FOOT)
            self.drawString(margin_x, y_ft, "Formato Técnico Referencial - Normativa Vial MTC (Perú)")
            self.drawRightString(A4[0] - margin_x, y_ft, f"Página {self._pageNumber} de {total_pages}")
            self.restoreState()

    # Estilos tipográficos fieles a la plantilla
    s_hdr_title = ParagraphStyle("HdrTitle", fontName=f_bold, fontSize=11.5, leading=13.8, textColor=colors.white, alignment=TA_CENTER)
    s_hdr_sub = ParagraphStyle("HdrSub", fontName=f_reg, fontSize=7.4, leading=9.3, textColor=colors.HexColor("#DBEAFE"), alignment=TA_CENTER)
    s_hdr_logo_ph = ParagraphStyle("HdrLogoPh", fontName=f_bold, fontSize=7.6, leading=9.5, textColor=C_TEXT_MUTED, alignment=TA_CENTER)
    s_meta = ParagraphStyle("Meta", fontName=f_reg, fontSize=7.5, leading=10.6, textColor=C_TEXT_LBL, alignment=TA_LEFT)

    s_sec = ParagraphStyle("SecBar", fontName=f_bold, fontSize=8.8, leading=11.0, textColor=colors.white, alignment=TA_LEFT)
    s_lbl = ParagraphStyle("Lbl", fontName=f_bold, fontSize=7.7, leading=9.6, textColor=C_TEXT_LBL, alignment=TA_LEFT)
    s_val = ParagraphStyle("Val", fontName=f_reg, fontSize=7.8, leading=10.2, textColor=C_TEXT_DARK, alignment=TA_LEFT)

    s_th_b = ParagraphStyle("ThB", fontName=f_bold, fontSize=7.1, leading=8.6, textColor=C_PRIMARY, alignment=TA_CENTER)
    s_td_b_c = ParagraphStyle("TdBC", fontName=f_reg, fontSize=7.3, leading=9.0, textColor=C_TEXT_DARK, alignment=TA_CENTER)
    s_td_b_l = ParagraphStyle("TdBL", fontName=f_reg, fontSize=7.1, leading=8.8, textColor=C_TEXT_DARK, alignment=TA_LEFT)
    s_tot_lbl = ParagraphStyle("TotLbl", fontName=f_bold, fontSize=7.6, leading=9.4, textColor=C_PRIMARY, alignment=TA_RIGHT)
    s_tot_val = ParagraphStyle("TotVal", fontName=f_bold, fontSize=7.6, leading=9.4, textColor=C_TEXT_DARK, alignment=TA_CENTER)

    s_note = ParagraphStyle("Note", fontName=f_ital, fontSize=6.9, leading=9.0, textColor=C_TEXT_NOTE, alignment=TA_LEFT)
    s_seq = ParagraphStyle("Seq", fontName=f_reg, fontSize=7.4, leading=9.8, textColor=C_TEXT_DARK, alignment=TA_LEFT)
    s_photo_lbl = ParagraphStyle("PhotoLbl", fontName=f_reg, fontSize=7.4, leading=10.0, textColor=C_TEXT_LBL, alignment=TA_LEFT)
    s_obs_hdr = ParagraphStyle("ObsHdr", fontName=f_bold, fontSize=7.7, leading=9.6, textColor=C_TEXT_LBL, alignment=TA_LEFT)
    s_obs_txt = ParagraphStyle("ObsTxt", fontName=f_reg, fontSize=7.5, leading=9.8, textColor=C_TEXT_DARK, alignment=TA_LEFT)
    s_sig = ParagraphStyle("Sig", fontName=f_reg, fontSize=7.5, leading=10.2, textColor=C_TEXT_LBL, alignment=TA_CENTER)

    def _build_header(hoja_num: int, subtitle_html: str) -> Table:
        # Col 1: Logo Municipalidad de Lima
        if resolved_logo:
            try:
                pil_logo = PILImage.open(io.BytesIO(resolved_logo))
                lw, lh = pil_logo.size
                max_w, max_h = 101.0, 52.0
                scale = min(max_w / max(lw, 1), max_h / max(lh, 1))
                logo_cell: Any = RLImage(io.BytesIO(resolved_logo), width=lw * scale, height=lh * scale)
            except Exception:
                logo_cell = Paragraph("[LOGO ENTIDAD /<br/>MUNICIPALIDAD]", s_hdr_logo_ph)
        else:
            logo_cell = Paragraph("[LOGO ENTIDAD /<br/>MUNICIPALIDAD]", s_hdr_logo_ph)

        center_cell = [
            Paragraph("FICHA TÉCNICA DE INVENTARIO Y<br/>EVALUACIÓN DE BACHES", s_hdr_title),
            Spacer(1, 2.5),
            Paragraph(subtitle_html, s_hdr_sub),
        ]

        meta_html = (
            f"<b>Código Ficha:</b> {html.escape(data['codigo_ficha'])}<br/>"
            f"<b>Fecha:</b> {html.escape(data['fecha'])}<br/>"
            f"<b>Versión:</b> {html.escape(data['version'])}<br/>"
            f"<b>Hoja:</b> {hoja_num} de 2"
        )
        right_cell = Paragraph(meta_html, s_meta)

        hdr_tbl = Table(
            [[logo_cell, center_cell, right_cell]],
            colWidths=[113.3, 272.8, usable_w - 113.3 - 272.8],
            rowHeights=[66.0],
        )
        hdr_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), C_LBL_BG),
            ("BACKGROUND", (1, 0), (1, 0), C_PRIMARY),
            ("BACKGROUND", (2, 0), (2, 0), C_META_BG),
            ("BOX", (0, 0), (-1, -1), 1.0, C_PRIMARY),
            ("LINEAFTER", (0, 0), (1, 0), 0.7, C_BORDER),
            ("ALIGN", (0, 0), (0, 0), "CENTER"),
            ("ALIGN", (1, 0), (1, 0), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (0, 0), 5),
            ("RIGHTPADDING", (0, 0), (0, 0), 5),
            ("LEFTPADDING", (1, 0), (1, 0), 8),
            ("RIGHTPADDING", (1, 0), (1, 0), 8),
            ("LEFTPADDING", (2, 0), (2, 0), 7),
            ("RIGHTPADDING", (2, 0), (2, 0), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        return hdr_tbl

    def _build_section_bar(title_txt: str) -> Table:
        t = Table([[Paragraph(html.escape(title_txt), s_sec)]], colWidths=[usable_w], rowHeights=[19.5])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), C_PRIMARY),
            ("BOX", (0, 0), (-1, -1), 0.8, C_PRIMARY),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        return t

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=36.0,
        bottomMargin=36.0,
        title=f"Ficha Técnica MTC — {data['codigo_ficha']}",
        author="Baches Perú AI — Municipalidad de Lima / MTC",
    )

    story: List[Any] = []

    # =========================================================
    # HOJA 1 DE 2: HEADER + SECCIÓN A + SECCIÓN B + NOTAS
    # =========================================================
    story.append(_build_header(
        1,
        "Basado en el Manual de Carreteras: Mantenimiento o Conservación Vial<br/>e Inventarios Viales (MTC - Perú)",
    ))
    story.append(Spacer(1, 8.5))

    # --- SECCIÓN A ---
    story.append(_build_section_bar("A. DATOS GENERALES DE LA VÍA E INSPECCIÓN"))

    c1_w = 103.0
    c2_w = 154.9
    c3_w = 103.0
    c4_w = usable_w - c1_w - c2_w - c3_w

    clas_val = data["clasificacion_via"]
    clas_checks = InlineCheckGroup(
        [
            [
                ("Red Vial Nacional", clas_val == "Red Vial Nacional"),
                ("Red Vial Departamental", clas_val == "Red Vial Departamental"),
                ("Red Vial Vecinal / Rural", clas_val == "Red Vial Vecinal / Rural"),
            ],
            [
                ("Vía Urbana (Av. / Jr. / Calle)", clas_val == "Vía Urbana (Av. / Jr. / Calle)"),
            ],
        ],
        width=usable_w - c1_w - 10,
        font_size=7.7,
        line_h=11.5,
    )

    sup_val = data["tipo_superficie"]
    sup_checks = InlineCheckGroup(
        [
            [
                ("Pavimento Flexible (Asfalto)", sup_val == "Pavimento Flexible (Asfalto)"),
                ("Pavimento Rígido (Concreto)", sup_val == "Pavimento Rígido (Concreto)"),
                ("Afirmado / Trocha", sup_val == "Afirmado / Trocha"),
            ],
            [
                ("Adoquinado / Empedrado", sup_val == "Adoquinado / Empedrado"),
            ],
        ],
        width=usable_w - c1_w - 10,
        font_size=7.7,
        line_h=11.5,
    )

    clim_val = data["condicion_climatica"]
    clim_checks = InlineCheckGroup(
        [[
            ("Seco", clim_val == "Seco"),
            ("Húmedo", clim_val == "Húmedo"),
            ("Lluvia", clim_val == "Lluvia"),
        ]],
        width=c4_w - 8,
        font_size=7.6,
        line_h=11.5,
    )

    sec_a_rows = [
        [
            Paragraph("Entidad / Unidad<br/>Ejecutora:", s_lbl),
            Paragraph(html.escape(data["entidad"]), s_val),
            Paragraph("Código Ruta (SINAC):", s_lbl),
            Paragraph(html.escape(data["codigo_sinac"]), s_val),
        ],
        [
            Paragraph("Nombre de la Vía /<br/>Tramo:", s_lbl),
            Paragraph(html.escape(data["nombre_tramo"]), s_val),
            "",
            "",
        ],
        [
            Paragraph("Ubicación Política:", s_lbl),
            Paragraph(
                f"<b>Dpto.:</b> {html.escape(data['dpto'])} &nbsp;&nbsp;&nbsp;&nbsp; "
                f"<b>Prov.:</b> {html.escape(data['prov'])} &nbsp;&nbsp;&nbsp;&nbsp; "
                f"<b>Dist.:</b> {html.escape(data['dist'])}",
                s_val,
            ),
            "",
            "",
        ],
        [
            Paragraph("Coordenadas Inicio<br/>(UTM):", s_lbl),
            Paragraph(
                f"<b>E:</b> {html.escape(data['utm_ini_e'] or '______________')} &nbsp;&nbsp; "
                f"<b>N:</b> {html.escape(data['utm_ini_n'] or '______________')}",
                s_val,
            ),
            Paragraph("Coordenadas Fin<br/>(UTM):", s_lbl),
            Paragraph(
                f"<b>E:</b> {html.escape(data['utm_fin_e'] or '______________')} &nbsp;&nbsp; "
                f"<b>N:</b> {html.escape(data['utm_fin_n'] or '______________')}",
                s_val,
            ),
        ],
        [
            Paragraph("Progresiva Evaluada:", s_lbl),
            Paragraph(html.escape(data["progresiva_evaluada"]), s_val),
            Paragraph("Longitud del Tramo<br/>(m):", s_lbl),
            Paragraph(f"{html.escape(data['longitud_tramo_m'])} m", s_val),
        ],
        [
            Paragraph("Clasificación de Vía:", s_lbl),
            clas_checks,
            "",
            "",
        ],
        [
            Paragraph("Tipo de Superficie:", s_lbl),
            sup_checks,
            "",
            "",
        ],
        [
            Paragraph("Ancho Calzada /<br/>Carriles:", s_lbl),
            Paragraph(
                f"<b>Ancho:</b> {html.escape(data['ancho_calzada'])} m &nbsp;|&nbsp; "
                f"<b>N° Carriles:</b> {html.escape(data['num_carriles'])}",
                s_val,
            ),
            Paragraph("Condición Climática:", s_lbl),
            clim_checks,
        ],
    ]

    sec_a_tbl = Table(
        sec_a_rows,
        colWidths=[c1_w, c2_w, c3_w, c4_w],
        rowHeights=[29.0, 24.0, 23.0, 28.0, 25.0, 29.0, 29.0, 26.0],
    )
    sec_a_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), C_LBL_BG),
        ("BACKGROUND", (2, 0), (2, 0), C_LBL_BG),
        ("BACKGROUND", (2, 3), (2, 4), C_LBL_BG),
        ("BACKGROUND", (2, 7), (2, 7), C_LBL_BG),
        ("SPAN", (1, 1), (3, 1)),
        ("SPAN", (1, 2), (3, 2)),
        ("SPAN", (1, 5), (3, 5)),
        ("SPAN", (1, 6), (3, 6)),
        ("BOX", (0, 0), (-1, -1), 0.8, C_BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.55, C_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(sec_a_tbl)
    story.append(Spacer(1, 8.5))

    # --- SECCIÓN B ---
    story.append(_build_section_bar("B. REGISTRO, DIMENSIONAMIENTO Y METRADO DE BACHES EN CAMPO"))

    # Anchos exactos de las 10 columnas de la plantilla (suma = usable_w = 515.88 pt)
    b_widths = [25.8, 72.6, 56.7, 46.4, 46.4, 51.5, 51.5, 51.5, 56.7, usable_w - (25.8 + 72.6 + 56.7 + 46.4 + 46.4 + 51.5 + 51.5 + 51.5 + 56.7)]
    b_headers = [
        Paragraph("N°", s_th_b),
        Paragraph("Progresiva (Km)<br/>/ Dirección", s_th_b),
        Paragraph("Ubicación<br/>(Der/Izq/Eje)", s_th_b),
        Paragraph("Largo<br/>L (m)", s_th_b),
        Paragraph("Ancho<br/>A (m)", s_th_b),
        Paragraph("Profund.<br/>P (m)", s_th_b),
        Paragraph("Área<br/>(m²)", s_th_b),
        Paragraph("Volumen<br/>(m³)", s_th_b),
        Paragraph("Severidad<br/>(B / M / A)*", s_th_b),
        Paragraph("Causa<br/>Probable**", s_th_b),
    ]

    b_rows: List[List[Any]] = [b_headers]
    for r_item in data["table_b_rows"]:
        b_rows.append([
            Paragraph(r_item["num"], s_td_b_c),
            Paragraph(html.escape(r_item["prog_dir"]), s_td_b_l),
            Paragraph(html.escape(r_item["ubicacion"]), s_td_b_c),
            Paragraph(r_item["largo"], s_td_b_c),
            Paragraph(r_item["ancho"], s_td_b_c),
            Paragraph(r_item["prof"], s_td_b_c),
            Paragraph(r_item["area"], s_td_b_c),
            Paragraph(r_item["vol"], s_td_b_c),
            Paragraph(f"<b>{r_item['sev']}</b>" if r_item["sev"] else "", s_td_b_c),
            Paragraph(r_item["causa"], s_td_b_c),
        ])

    # Fila de totales
    b_rows.append([
        Paragraph("TOTAL METRADO DEL TRAMO EVALUADO:", s_tot_lbl),
        "", "", "", "", "",
        Paragraph(data["total_area"], s_tot_val),
        Paragraph(data["total_vol"], s_tot_val),
        "", "",
    ])

    b_row_heights = [28.0] + [20.5] * 12 + [21.5]
    sec_b_tbl = Table(b_rows, colWidths=b_widths, rowHeights=b_row_heights)
    sec_b_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_TH_BG),
        ("BACKGROUND", (0, -1), (-1, -1), C_LBL_BG),
        ("SPAN", (0, -1), (5, -1)),
        ("SPAN", (8, -1), (9, -1)),
        ("BOX", (0, 0), (-1, -1), 0.8, C_BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.55, C_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))
    story.append(sec_b_tbl)
    story.append(Spacer(1, 5.0))

    story.append(Paragraph(
        "*<b>Criterio de Severidad (MTC):</b> B = Baja (Profundidad &lt; 2.5 cm) | M = Media (Profundidad entre 2.5 cm y 5.0 cm) | A = Alta (Profundidad &gt; 5.0 cm, expone base/subbase).",
        s_note,
    ))
    story.append(Spacer(1, 1.5))
    story.append(Paragraph(
        "**<b>Causa Probable:</b> F1 = Fatiga / Piel de cocodrilo evolucionada | F2 = Filtración de agua / Drenaje deficiente | F3 = Deficiencia en mezcla o compactación | F4 = Sobrecarga vehicular.",
        s_note,
    ))

    # =========================================================
    # HOJA 2 DE 2: HEADER + SECCIÓN C + SECCIÓN D + SECCIÓN E
    # =========================================================
    story.append(PageBreak())
    story.append(_build_header(
        2,
        "Especificaciones de Intervención, Registro Fotográfico y Validación<br/>Técnica",
    ))
    story.append(Spacer(1, 8.5))

    # --- SECCIÓN C ---
    story.append(_build_section_bar("C. ESPECIFICACIONES TÉCNICAS DE INTERVENCIÓN RECOMENDADA (BACHEO)"))

    c_val_w = usable_w - c1_w - 10
    tb_set = data["tipo_bacheo"]
    mr_set = data["material_relleno"]
    rg_set = data["riego_imprimacion"]
    eq_set = data["equipos_requeridos"]
    fc_txt = data["fc_concreto"] or "_____"

    c_bacheo_chk = InlineCheckGroup(
        [
            [
                ("Bacheo Superficial (Carpeta asfáltica)", "Bacheo Superficial (Carpeta asfáltica)" in tb_set),
                ("Bacheo Profundo (Incluye reposición de base granular)", "Bacheo Profundo (Incluye reposición de base granular)" in tb_set),
            ],
            [
                ("Bacheo en Afirmado", "Bacheo en Afirmado" in tb_set),
            ],
        ],
        width=c_val_w,
        font_size=7.6,
        line_h=11.8,
    )
    c_mat_chk = InlineCheckGroup(
        [
            [
                ("Mezcla Asfáltica en Caliente (MAC)", "Mezcla Asfáltica en Caliente (MAC)" in mr_set),
                ("Mezcla Asfáltica en Frío", "Mezcla Asfáltica en Frío" in mr_set),
            ],
            [
                (f"Concreto Hidráulico (f'c = {fc_txt} kg/cm²)", "Concreto Hidráulico" in mr_set),
                ("Material de Cantera (Afirmado)", "Material de Cantera (Afirmado)" in mr_set),
            ],
        ],
        width=c_val_w,
        font_size=7.6,
        line_h=11.8,
    )
    c_riego_chk = InlineCheckGroup(
        [
            [
                ("Emulsión Asfáltica Catiónica (CSS-1 / CSS-1h)", "Emulsión Asfáltica Catiónica (CSS-1 / CSS-1h)" in rg_set),
                ("Asfalto Líquido MC-30 (Imprimación)", "Asfalto Líquido MC-30 (Imprimación)" in rg_set),
            ],
            [
                ("Asfalto Líquido RC-250 (Liga)", "Asfalto Líquido RC-250 (Liga)" in rg_set),
                ("No aplica", "No aplica" in rg_set),
            ],
        ],
        width=c_val_w,
        font_size=7.6,
        line_h=11.8,
    )
    c_eq_chk = InlineCheckGroup(
        [
            [
                ("Cortadora de pavimento (disco diamantado)", "Cortadora de pavimento (disco diamantado)" in eq_set),
                ("Compactador vibratorio (plancha / rodillo)", "Compactador vibratorio (plancha / rodillo)" in eq_set),
            ],
            [
                ("Compresora de aire / Soplador", "Compresora de aire / Soplador" in eq_set),
                ("Volquete / Camión imprimador", "Volquete / Camión imprimador" in eq_set),
            ],
            [
                ("Herramientas manuales y señalización vial", "Herramientas manuales y señalización vial" in eq_set),
            ],
        ],
        width=c_val_w,
        font_size=7.6,
        line_h=11.5,
    )
    seq_para = Paragraph(
        "1. Señalización y seguridad vial → 2. Trazado rectangular y corte vertical de bordes → 3. Demolición y "
        "extracción de material deteriorado → 4. Limpieza y barrido con aire a presión → 5. Aplicación de riego de liga/"
        "imprimación → 6. Colocación y extendido de mezcla → 7. Compactación hasta alcanzar densidad especificada "
        "→ 8. Limpieza final.",
        s_seq,
    )

    sec_c_tbl = Table(
        [
            [Paragraph("Tipo de Bacheo:", s_lbl), c_bacheo_chk],
            [Paragraph("Material de Relleno:", s_lbl), c_mat_chk],
            [Paragraph("Riego / Imprimación:", s_lbl), c_riego_chk],
            [Paragraph("Equipos Requeridos:", s_lbl), c_eq_chk],
            [Paragraph("Secuencia<br/>Constructiva Básica<br/>(MTC):", s_lbl), seq_para],
        ],
        colWidths=[c1_w, usable_w - c1_w],
        rowHeights=[30.0, 30.0, 30.0, 41.0, 46.0],
    )
    sec_c_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), C_LBL_BG),
        ("BOX", (0, 0), (-1, -1), 0.8, C_BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.55, C_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(sec_c_tbl)
    story.append(Spacer(1, 9.0))

    # --- SECCIÓN D: PANEL FOTOGRÁFICO 2x2 ---
    story.append(_build_section_bar("D. PANEL FOTOGRÁFICO DE EVIDENCIA EN CAMPO"))
    story.append(Spacer(1, 5.0))

    slot_w = 247.5
    slot_h = 91.0
    gap_w = usable_w - 2.0 * slot_w

    photo_subtitles = [
        "Vista panorámica del tramo y ubicación del bache",
        "Detalle con flexómetro / regla mostrando dimensiones",
        "Detalle de profundidad / estado de capa inferior",
        "Entorno vial / sistema de drenaje cercano",
    ]

    def _photo_caption_para(idx_0: int) -> Paragraph:
        ph = photos[idx_0] if isinstance(photos[idx_0], dict) else {}
        cap = (ph.get("caption") or "").strip() if ph else ""
        ref = (ph.get("ref") or "").strip() if ph else ""
        cap_txt = html.escape(cap) if cap else "______________________________"
        ref_txt = html.escape(ref) if ref else "_________________________"
        return Paragraph(
            f"<b>Foto N° {idx_0 + 1:02d}:</b> {cap_txt}<br/><b>Progresiva / Ref.:</b> {ref_txt}",
            s_photo_lbl,
        )

    panel_rows = [
        [
            PhotoSlotFlowable(slot_w, slot_h, 1, photo_subtitles[0], photos[0]),
            "",
            PhotoSlotFlowable(slot_w, slot_h, 2, photo_subtitles[1], photos[1]),
        ],
        [
            _photo_caption_para(0),
            "",
            _photo_caption_para(1),
        ],
        [
            PhotoSlotFlowable(slot_w, slot_h, 3, photo_subtitles[2], photos[2]),
            "",
            PhotoSlotFlowable(slot_w, slot_h, 4, photo_subtitles[3], photos[3]),
        ],
        [
            _photo_caption_para(2),
            "",
            _photo_caption_para(3),
        ],
    ]
    panel_tbl = Table(
        panel_rows,
        colWidths=[slot_w, gap_w, slot_w],
        rowHeights=[slot_h + 2, 26.0, slot_h + 2, 26.0],
    )
    panel_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(panel_tbl)
    story.append(Spacer(1, 6.0))

    # --- SECCIÓN E: OBSERVACIONES Y CONFORMIDAD ---
    story.append(_build_section_bar("E. OBSERVACIONES TÉCNICAS Y CONFORMIDAD"))

    obs_box = Table(
        [[
            [
                Paragraph("Observaciones / Recomendaciones adicionales:", s_obs_hdr),
                Spacer(1, 2.0),
                Paragraph(html.escape(data["observaciones"][:460]), s_obs_txt),
            ]
        ]],
        colWidths=[usable_w],
        rowHeights=[52.0],
    )
    obs_box.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.75, C_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(obs_box)
    story.append(Spacer(1, 34.0))

    # 3 Firmas con líneas superiores exactas (#374151)
    sig_col_w = usable_w / 3.0
    sig_tbl = Table(
        [
            [
                Paragraph(
                    "<b>Elaborado por (Inspector / Técnico):</b><br/>"
                    f"Nombre: {html.escape(data['elaborado_nombre'] or '________________________')}<br/>"
                    f"DNI / CIP: {html.escape(data['elaborado_id'] or '______________________')}",
                    s_sig,
                ),
                Paragraph(
                    "<b>Revisado por (Residente / Especialista):</b><br/>"
                    f"Nombre: {html.escape(data['revisado_nombre'] or '________________________')}<br/>"
                    f"Reg. CIP N°: {html.escape(data['revisado_cip'] or '____________________')}",
                    s_sig,
                ),
                Paragraph(
                    "<b>V° B° Supervisión / Entidad:</b><br/>"
                    f"Nombre: {html.escape(data['vb_nombre'] or '________________________')}<br/>"
                    f"Cargo / CIP: {html.escape(data['vb_cargo'] or '____________________')}",
                    s_sig,
                ),
            ]
        ],
        colWidths=[sig_col_w, sig_col_w, sig_col_w],
    )
    sig_tbl.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (0, 0), 0.85, C_TEXT_CHK),
        ("LINEABOVE", (1, 0), (1, 0), 0.85, C_TEXT_CHK),
        ("LINEABOVE", (2, 0), (2, 0), 0.85, C_TEXT_CHK),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(sig_tbl)

    doc.build(story, canvasmaker=MTCFooterCanvas)
    return buf.getvalue()


# ---------------------------------------------------------
# EXPORTADOR HTML EXACTO (MISMA ESTRUCTURA, COLORES Y LOGO)
# ---------------------------------------------------------
def build_technical_sheet_html(
    report: InspectionReportOutput,
    summary: Optional[TelemetrySummary] = None,
    municipio_cliente: Optional[str] = None,
    records: Optional[List[PotholeRecord]] = None,
    meta_overrides: Optional[Dict[str, Any]] = None,
    logo_bytes: Optional[bytes] = None,
    panel_photos: Optional[List[Optional[Dict[str, Any]]]] = None,
) -> str:
    """Genera el documento HTML imprimible con estructura, colores y logo idénticos a la plantilla MTC."""
    data = _derive_mtc_sheet_data(
        report=report,
        summary=summary,
        records=records,
        municipio_cliente=municipio_cliente,
        meta_overrides=meta_overrides,
    )
    resolved_logo = _load_logo_bytes(logo_bytes)
    if resolved_logo:
        logo_b64 = base64.b64encode(resolved_logo).decode("ascii")
        logo_tag = f'<img src="data:image/png;base64,{logo_b64}" alt="Logo Entidad" class="logo-img" />'
    else:
        logo_tag = '<div class="logo-ph">[LOGO ENTIDAD /<br/>MUNICIPALIDAD]</div>'

    photos = list(panel_photos or [])
    while len(photos) < 4:
        photos.append(None)

    def _chk(label: str, checked: bool) -> str:
        mark = "&#9745;" if checked else "&#9744;"
        cls = "chk on" if checked else "chk"
        return f'<span class="chk-item"><span class="{cls}">{mark}</span> {html.escape(label)}</span>'

    def _hdr_html(hoja: int, sub_html: str) -> str:
        return f"""
        <table class="hdr-tbl">
          <tr>
            <td class="hdr-logo">{logo_tag}</td>
            <td class="hdr-center">
              <div class="hdr-title">FICHA TÉCNICA DE INVENTARIO Y<br/>EVALUACIÓN DE BACHES</div>
              <div class="hdr-sub">{sub_html}</div>
            </td>
            <td class="hdr-meta">
              <div><strong>Código Ficha:</strong> {html.escape(data['codigo_ficha'])}</div>
              <div><strong>Fecha:</strong> {html.escape(data['fecha'])}</div>
              <div><strong>Versión:</strong> {html.escape(data['version'])}</div>
              <div><strong>Hoja:</strong> {hoja} de 2</div>
            </td>
          </tr>
        </table>"""

    b_rows_html = []
    for r in data["table_b_rows"]:
        b_rows_html.append(
            f"<tr>"
            f"<td class='c'>{r['num']}</td>"
            f"<td>{html.escape(r['prog_dir'])}</td>"
            f"<td class='c'>{html.escape(r['ubicacion'])}</td>"
            f"<td class='c'>{r['largo']}</td>"
            f"<td class='c'>{r['ancho']}</td>"
            f"<td class='c'>{r['prof']}</td>"
            f"<td class='c'>{r['area']}</td>"
            f"<td class='c'>{r['vol']}</td>"
            f"<td class='c'><strong>{r['sev']}</strong></td>"
            f"<td class='c'>{r['causa']}</td>"
            f"</tr>"
        )

    photo_subtitles = [
        "Vista panorámica del tramo y ubicación del bache",
        "Detalle con flexómetro / regla mostrando dimensiones",
        "Detalle de profundidad / estado de capa inferior",
        "Entorno vial / sistema de drenaje cercano",
    ]

    def _photo_card(idx_0: int) -> str:
        ph = photos[idx_0] if isinstance(photos[idx_0], dict) else {}
        img_bytes = ph.get("bytes") if ph else None
        if img_bytes:
            b64 = base64.b64encode(img_bytes).decode("ascii")
            box_inner = f'<img src="data:image/jpeg;base64,{b64}" alt="Foto {idx_0+1:02d}" class="photo-img" />'
        else:
            box_inner = f'<div class="photo-ph-title">[INSERTAR FOTOGRAFÍA N° {idx_0+1:02d}]</div><div class="photo-ph-sub">{photo_subtitles[idx_0]}</div>'
        cap = html.escape(ph.get("caption") or "______________________________") if ph else "______________________________"
        ref = html.escape(ph.get("ref") or "_________________________") if ph else "_________________________"
        return f"""
        <div class="photo-card">
          <div class="photo-box">{box_inner}</div>
          <div class="photo-cap"><strong>Foto N° {idx_0+1:02d}:</strong> {cap}<br/><strong>Progresiva / Ref.:</strong> {ref}</div>
        </div>"""

    clas_val = data["clasificacion_via"]
    sup_val = data["tipo_superficie"]
    clim_val = data["condicion_climatica"]
    tb_set = data["tipo_bacheo"]
    mr_set = data["material_relleno"]
    rg_set = data["riego_imprimacion"]
    eq_set = data["equipos_requeridos"]
    fc_txt = data["fc_concreto"] or "_____"

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<title>Ficha Técnica MTC — {html.escape(data['codigo_ficha'])}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: 'Liberation Sans', Arial, 'Segoe UI', sans-serif; background: #E5E7EB; margin: 18px auto; color: {HEX_TEXT_DARK}; font-size: 11px; }}
  .page {{ width: 210mm; min-height: 297mm; background: #FFFFFF; margin: 0 auto 18px; padding: 14mm; box-shadow: 0 2px 12px rgba(0,0,0,0.12); display: flex; flex-direction: column; justify-content: space-between; }}
  .hdr-tbl {{ width: 100%; border-collapse: collapse; border: 1.5px solid {HEX_PRIMARY}; margin-bottom: 10px; }}
  .hdr-tbl td {{ border: 1px solid {HEX_BORDER}; vertical-align: middle; }}
  .hdr-logo {{ width: 22%; background: {HEX_LABEL_BG}; text-align: center; padding: 6px; }}
  .logo-img {{ max-width: 100%; max-height: 54px; object-fit: contain; display: block; margin: 0 auto; }}
  .logo-ph {{ font-size: 10px; font-weight: 700; color: {HEX_TEXT_MUTED}; }}
  .hdr-center {{ width: 53%; background: {HEX_PRIMARY}; color: #FFFFFF; text-align: center; padding: 8px 10px; }}
  .hdr-title {{ font-size: 15px; font-weight: 700; line-height: 1.2; }}
  .hdr-sub {{ font-size: 9.8px; color: {HEX_TH_BG}; margin-top: 4px; line-height: 1.25; }}
  .hdr-meta {{ width: 25%; background: {HEX_META_BG}; padding: 6px 8px; font-size: 9.8px; line-height: 1.45; color: {HEX_TEXT_LBL}; }}
  .sec-bar {{ background: {HEX_PRIMARY}; color: #FFFFFF; font-weight: 700; font-size: 11.5px; padding: 5px 8px; margin-top: 8px; }}
  table.grid {{ width: 100%; border-collapse: collapse; }}
  table.grid th, table.grid td {{ border: 1px solid {HEX_BORDER}; padding: 4px 6px; vertical-align: middle; }}
  td.lbl {{ background: {HEX_LABEL_BG}; font-weight: 700; color: {HEX_TEXT_LBL}; width: 20%; font-size: 10.2px; }}
  table.tbl-b th {{ background: {HEX_TH_BG}; color: {HEX_PRIMARY}; font-weight: 700; text-align: center; font-size: 9.6px; padding: 5px 3px; }}
  table.tbl-b td {{ height: 22px; font-size: 10px; }}
  table.tbl-b tr.tot td {{ background: {HEX_LABEL_BG}; font-weight: 700; color: {HEX_PRIMARY}; }}
  td.c {{ text-align: center; }}
  td.r {{ text-align: right; }}
  .chk-row {{ line-height: 1.55; }}
  .chk-item {{ display: inline-block; margin-right: 12px; font-size: 10.2px; }}
  .chk {{ color: {HEX_TEXT_CHK}; font-size: 12px; }}
  .chk.on {{ color: {HEX_PRIMARY}; font-weight: 700; }}
  .notes {{ font-size: 9.3px; font-style: italic; color: {HEX_TEXT_NOTE}; margin-top: 6px; line-height: 1.4; }}
  .photo-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 8px; }}
  .photo-box {{ height: 112px; background: {HEX_PHOTO_BG}; border: 1px dashed {HEX_BORDER}; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; padding: 4px; overflow: hidden; }}
  .photo-img {{ max-width: 100%; max-height: 100%; object-fit: contain; }}
  .photo-ph-title {{ font-weight: 700; color: {HEX_TEXT_MUTED}; font-size: 10.5px; }}
  .photo-ph-sub {{ color: {HEX_TEXT_MUTED}; font-size: 9.6px; margin-top: 3px; }}
  .photo-cap {{ font-size: 9.8px; color: {HEX_TEXT_LBL}; margin-top: 4px; line-height: 1.4; }}
  .obs-box {{ border: 1px solid {HEX_BORDER}; min-height: 62px; padding: 6px 8px; font-size: 10px; line-height: 1.4; }}
  .sig-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 22px; margin-top: 42px; text-align: center; font-size: 9.8px; color: {HEX_TEXT_LBL}; }}
  .sig-line {{ border-top: 1px solid {HEX_TEXT_CHK}; margin-bottom: 5px; }}
  .page-foot {{ border-top: 1px solid {HEX_BORDER}; padding-top: 4px; margin-top: 10px; display: flex; justify-content: space-between; font-size: 9.5px; color: {HEX_TEXT_FOOT}; }}
  @media print {{
    body {{ background: #fff; margin: 0; }}
    .page {{ box-shadow: none; margin: 0; page-break-after: always; }}
    .page:last-child {{ page-break-after: auto; }}
    .hdr-center, .sec-bar, td.lbl, table.tbl-b th, table.tbl-b tr.tot td {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  }}
</style>
</head>
<body>
  <!-- HOJA 1 -->
  <div class="page">
    <div>
      {_hdr_html(1, "Basado en el Manual de Carreteras: Mantenimiento o Conservación Vial<br/>e Inventarios Viales (MTC - Perú)")}
      <div class="sec-bar">A. DATOS GENERALES DE LA VÍA E INSPECCIÓN</div>
      <table class="grid">
        <tr>
          <td class="lbl">Entidad / Unidad Ejecutora:</td>
          <td style="width:30%;">{html.escape(data['entidad'])}</td>
          <td class="lbl">Código Ruta (SINAC):</td>
          <td style="width:30%;">{html.escape(data['codigo_sinac'])}</td>
        </tr>
        <tr>
          <td class="lbl">Nombre de la Vía / Tramo:</td>
          <td colspan="3">{html.escape(data['nombre_tramo'])}</td>
        </tr>
        <tr>
          <td class="lbl">Ubicación Política:</td>
          <td colspan="3"><strong>Dpto.:</strong> {html.escape(data['dpto'])} &nbsp;&nbsp;&nbsp;&nbsp; <strong>Prov.:</strong> {html.escape(data['prov'])} &nbsp;&nbsp;&nbsp;&nbsp; <strong>Dist.:</strong> {html.escape(data['dist'])}</td>
        </tr>
        <tr>
          <td class="lbl">Coordenadas Inicio (UTM):</td>
          <td><strong>E:</strong> {html.escape(data['utm_ini_e'] or '______________')} &nbsp; <strong>N:</strong> {html.escape(data['utm_ini_n'] or '______________')}</td>
          <td class="lbl">Coordenadas Fin (UTM):</td>
          <td><strong>E:</strong> {html.escape(data['utm_fin_e'] or '______________')} &nbsp; <strong>N:</strong> {html.escape(data['utm_fin_n'] or '______________')}</td>
        </tr>
        <tr>
          <td class="lbl">Progresiva Evaluada:</td>
          <td>{html.escape(data['progresiva_evaluada'])}</td>
          <td class="lbl">Longitud del Tramo (m):</td>
          <td>{html.escape(data['longitud_tramo_m'])} m</td>
        </tr>
        <tr>
          <td class="lbl">Clasificación de Vía:</td>
          <td colspan="3" class="chk-row">
            {_chk("Red Vial Nacional", clas_val == "Red Vial Nacional")}
            {_chk("Red Vial Departamental", clas_val == "Red Vial Departamental")}
            {_chk("Red Vial Vecinal / Rural", clas_val == "Red Vial Vecinal / Rural")}<br/>
            {_chk("Vía Urbana (Av. / Jr. / Calle)", clas_val == "Vía Urbana (Av. / Jr. / Calle)")}
          </td>
        </tr>
        <tr>
          <td class="lbl">Tipo de Superficie:</td>
          <td colspan="3" class="chk-row">
            {_chk("Pavimento Flexible (Asfalto)", sup_val == "Pavimento Flexible (Asfalto)")}
            {_chk("Pavimento Rígido (Concreto)", sup_val == "Pavimento Rígido (Concreto)")}
            {_chk("Afirmado / Trocha", sup_val == "Afirmado / Trocha")}<br/>
            {_chk("Adoquinado / Empedrado", sup_val == "Adoquinado / Empedrado")}
          </td>
        </tr>
        <tr>
          <td class="lbl">Ancho Calzada / Carriles:</td>
          <td><strong>Ancho:</strong> {html.escape(data['ancho_calzada'])} m &nbsp;|&nbsp; <strong>N° Carriles:</strong> {html.escape(data['num_carriles'])}</td>
          <td class="lbl">Condición Climática:</td>
          <td>{_chk("Seco", clim_val == "Seco")} {_chk("Húmedo", clim_val == "Húmedo")} {_chk("Lluvia", clim_val == "Lluvia")}</td>
        </tr>
      </table>

      <div class="sec-bar">B. REGISTRO, DIMENSIONAMIENTO Y METRADO DE BACHES EN CAMPO</div>
      <table class="grid tbl-b">
        <thead>
          <tr>
            <th style="width:5%;">N°</th>
            <th style="width:14%;">Progresiva (Km)<br/>/ Dirección</th>
            <th style="width:11%;">Ubicación<br/>(Der/Izq/Eje)</th>
            <th style="width:9%;">Largo<br/>L (m)</th>
            <th style="width:9%;">Ancho<br/>A (m)</th>
            <th style="width:10%;">Profund.<br/>P (m)</th>
            <th style="width:10%;">Área<br/>(m²)</th>
            <th style="width:10%;">Volumen<br/>(m³)</th>
            <th style="width:11%;">Severidad<br/>(B / M / A)*</th>
            <th style="width:11%;">Causa<br/>Probable**</th>
          </tr>
        </thead>
        <tbody>
          {''.join(b_rows_html)}
          <tr class="tot">
            <td colspan="6" class="r">TOTAL METRADO DEL TRAMO EVALUADO:</td>
            <td class="c">{data['total_area']}</td>
            <td class="c">{data['total_vol']}</td>
            <td colspan="2"></td>
          </tr>
        </tbody>
      </table>
      <div class="notes">
        *<strong>Criterio de Severidad (MTC):</strong> B = Baja (Profundidad &lt; 2.5 cm) | M = Media (Profundidad entre 2.5 cm y 5.0 cm) | A = Alta (Profundidad &gt; 5.0 cm, expone base/subbase).<br/>
        **<strong>Causa Probable:</strong> F1 = Fatiga / Piel de cocodrilo evolucionada | F2 = Filtración de agua / Drenaje deficiente | F3 = Deficiencia en mezcla o compactación | F4 = Sobrecarga vehicular.
      </div>
    </div>
    <div class="page-foot"><span>Formato Técnico Referencial - Normativa Vial MTC (Perú)</span><span>Página 1 de 2</span></div>
  </div>

  <!-- HOJA 2 -->
  <div class="page">
    <div>
      {_hdr_html(2, "Especificaciones de Intervención, Registro Fotográfico y Validación<br/>Técnica")}
      <div class="sec-bar">C. ESPECIFICACIONES TÉCNICAS DE INTERVENCIÓN RECOMENDADA (BACHEO)</div>
      <table class="grid">
        <tr>
          <td class="lbl">Tipo de Bacheo:</td>
          <td class="chk-row">
            {_chk("Bacheo Superficial (Carpeta asfáltica)", "Bacheo Superficial (Carpeta asfáltica)" in tb_set)}
            {_chk("Bacheo Profundo (Incluye reposición de base granular)", "Bacheo Profundo (Incluye reposición de base granular)" in tb_set)}<br/>
            {_chk("Bacheo en Afirmado", "Bacheo en Afirmado" in tb_set)}
          </td>
        </tr>
        <tr>
          <td class="lbl">Material de Relleno:</td>
          <td class="chk-row">
            {_chk("Mezcla Asfáltica en Caliente (MAC)", "Mezcla Asfáltica en Caliente (MAC)" in mr_set)}
            {_chk("Mezcla Asfáltica en Frío", "Mezcla Asfáltica en Frío" in mr_set)}<br/>
            {_chk(f"Concreto Hidráulico (f'c = {fc_txt} kg/cm²)", "Concreto Hidráulico" in mr_set)}
            {_chk("Material de Cantera (Afirmado)", "Material de Cantera (Afirmado)" in mr_set)}
          </td>
        </tr>
        <tr>
          <td class="lbl">Riego / Imprimación:</td>
          <td class="chk-row">
            {_chk("Emulsión Asfáltica Catiónica (CSS-1 / CSS-1h)", "Emulsión Asfáltica Catiónica (CSS-1 / CSS-1h)" in rg_set)}
            {_chk("Asfalto Líquido MC-30 (Imprimación)", "Asfalto Líquido MC-30 (Imprimación)" in rg_set)}<br/>
            {_chk("Asfalto Líquido RC-250 (Liga)", "Asfalto Líquido RC-250 (Liga)" in rg_set)}
            {_chk("No aplica", "No aplica" in rg_set)}
          </td>
        </tr>
        <tr>
          <td class="lbl">Equipos Requeridos:</td>
          <td class="chk-row">
            {_chk("Cortadora de pavimento (disco diamantado)", "Cortadora de pavimento (disco diamantado)" in eq_set)}
            {_chk("Compactador vibratorio (plancha / rodillo)", "Compactador vibratorio (plancha / rodillo)" in eq_set)}<br/>
            {_chk("Compresora de aire / Soplador", "Compresora de aire / Soplador" in eq_set)}
            {_chk("Volquete / Camión imprimador", "Volquete / Camión imprimador" in eq_set)}<br/>
            {_chk("Herramientas manuales y señalización vial", "Herramientas manuales y señalización vial" in eq_set)}
          </td>
        </tr>
        <tr>
          <td class="lbl">Secuencia Constructiva Básica (MTC):</td>
          <td style="font-size:10px;line-height:1.4;">1. Señalización y seguridad vial → 2. Trazado rectangular y corte vertical de bordes → 3. Demolición y extracción de material deteriorado → 4. Limpieza y barrido con aire a presión → 5. Aplicación de riego de liga/imprimación → 6. Colocación y extendido de mezcla → 7. Compactación hasta alcanzar densidad especificada → 8. Limpieza final.</td>
        </tr>
      </table>

      <div class="sec-bar">D. PANEL FOTOGRÁFICO DE EVIDENCIA EN CAMPO</div>
      <div class="photo-grid">
        {_photo_card(0)}
        {_photo_card(1)}
        {_photo_card(2)}
        {_photo_card(3)}
      </div>

      <div class="sec-bar">E. OBSERVACIONES TÉCNICAS Y CONFORMIDAD</div>
      <div class="obs-box">
        <strong>Observaciones / Recomendaciones adicionales:</strong><br/>
        {html.escape(data['observaciones'])}
      </div>
      <div class="sig-grid">
        <div>
          <div class="sig-line"></div>
          <strong>Elaborado por (Inspector / Técnico):</strong><br/>
          Nombre: {html.escape(data['elaborado_nombre'] or '________________________')}<br/>
          DNI / CIP: {html.escape(data['elaborado_id'] or '______________________')}
        </div>
        <div>
          <div class="sig-line"></div>
          <strong>Revisado por (Residente / Especialista):</strong><br/>
          Nombre: {html.escape(data['revisado_nombre'] or '________________________')}<br/>
          Reg. CIP N°: {html.escape(data['revisado_cip'] or '____________________')}
        </div>
        <div>
          <div class="sig-line"></div>
          <strong>V° B° Supervisión / Entidad:</strong><br/>
          Nombre: {html.escape(data['vb_nombre'] or '________________________')}<br/>
          Cargo / CIP: {html.escape(data['vb_cargo'] or '____________________')}
        </div>
      </div>
    </div>
    <div class="page-foot"><span>Formato Técnico Referencial - Normativa Vial MTC (Perú)</span><span>Página 2 de 2</span></div>
  </div>
</body>
</html>"""
