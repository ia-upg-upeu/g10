"""Esquemas Pydantic v2 para validación estricta de datos, herramientas y salidas del agente."""
from __future__ import annotations
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field, field_validator


class PotholeRecord(BaseModel):
    id_reporte: str = Field(..., description="Identificador único del registro de campo")
    track_id: Optional[str] = Field(default=None, description="ID de seguimiento en Baches Perú")
    timestamp: Optional[str] = Field(default=None, description="Marca de tiempo de captura")
    via_tramo: str = Field(default="Tramo no especificado", description="Nombre de vía o tramo")
    region: str = Field(default="Costa", description="Región natural (Costa, Sierra, Selva)")
    tipo_via: str = Field(default="Colectora", description="Clasificación CE.010 (Local, Colectora, Arterial, Expresa)")
    lat: Optional[float] = Field(default=None, description="Latitud WGS84")
    lon: Optional[float] = Field(default=None, description="Longitud WGS84")
    gps_precision_m: Optional[float] = Field(default=None, description="Precisión GPS en metros")
    confianza: float = Field(default=0.5, ge=0.0, le=1.0, description="Confianza del detector")
    severidad_visual: Literal["BAJA", "MEDIA", "ALTA"] = Field(default="MEDIA")
    area_px: int = Field(default=0, ge=0, description="Área en píxeles de la máscara dominante")
    area_rel_pct: float = Field(default=0.0, ge=0.0, le=100.0, description="Fracción relativa del fotograma (%)")
    area_monocular_m2_est: Optional[float] = Field(default=None, ge=0.0, description="Estimación monocular preliminar (m²), NO calibrada")
    diametro_monocular_m_est: Optional[float] = Field(default=None, ge=0.0, description="Diámetro equivalente estimado (m), NO calibrado")
    distancia_m_est: Optional[float] = Field(default=None, ge=0.0, description="Distancia monocular preliminar (m)")
    monocular_valido: bool = Field(default=True, description="Bandera de validez de la interfaz móvil")
    inferencia_ms: Optional[float] = Field(default=None, ge=0.0)
    ciclo_total_ms: Optional[float] = Field(default=None, ge=0.0)
    condicion_captura: str = Field(default="Diurno despejado")
    luminancia_media: Optional[float] = Field(default=None, ge=0.0, le=255.0)
    observaciones: str = Field(default="")

    @field_validator("severidad_visual", mode="before")
    @classmethod
    def normalize_severity(cls, v: Any) -> str:
        s = str(v or "MEDIA").strip().upper()
        if s in ("LOW", "BAJA", "1", "LEVE"):
            return "BAJA"
        if s in ("HIGH", "ALTA", "3", "SEVERA", "SEVERO"):
            return "ALTA"
        return "MEDIA"


class SecurityScanResult(BaseModel):
    is_safe: bool
    risk_level: Literal["NONE", "LOW", "MEDIUM", "HIGH"]
    detected_patterns: List[str] = Field(default_factory=list)
    sanitized_text: str
    recommendation: str


class NormativeChunk(BaseModel):
    chunk_id: str
    document: str
    chapter: str
    section: str
    page: str
    text: str
    score: float = 0.0
    keywords: List[str] = Field(default_factory=list)

    @property
    def citation(self) -> str:
        return f"[{self.document} | {self.section}, {self.page}]"


class VisualContextResult(BaseModel):
    width: int
    height: int
    mean_luminance: float
    glare_ratio_pct: float
    is_low_light: bool
    is_high_glare: bool
    environment_alert: Optional[str] = None
    model_used: str
    detections_count: int
    total_area_px: int
    area_rel_pct: float
    estimated_severity: Literal["SIN_DETECCION", "BAJA", "MEDIA", "ALTA"]
    avg_confidence: float
    detections: List[Dict[str, Any]] = Field(default_factory=list)
    latency_ms: float = 0.0


class MTCSectionAssessment(BaseModel):
    tramo_longitud_m: float = 200.0
    total_baches: int
    baches_por_200m: float
    densidad_clase_mtc: Literal["SIN_FALLAS", "LEVE (<4)", "MODERADO (4-10)", "SEVERO (>10)"]
    puntaje_descuento_baches: float
    calificacion_estimada_1000: float
    condicion_preliminar: Literal["BUENO (>800)", "REGULAR (300-800)", "MALO (<=300)"]
    conservacion_sugerida: str
    incumple_nivel_servicio_0pct: bool


class TelemetrySummary(BaseModel):
    total_registros: int
    conteo_severidad: Dict[str, int]
    registros_con_gps: int
    registros_sin_gps: int
    registros_baja_iluminacion: int
    registros_lluvia_reflejo: int
    registros_monocular_invalido: int
    confianza_media: float
    latencia_inferencia_media_ms: Optional[float] = None
    tramos_afectados: List[str]
    regiones: List[str]
    evaluacion_mtc: MTCSectionAssessment
    alertas_seguridad_datos: List[str] = Field(default_factory=list)


class InspectionReportOutput(BaseModel):
    titulo: str
    fecha_generacion: str
    modo_llm: str
    resumen_ejecutivo: str
    markdown_report: str
    citas_normativas: List[str]
    alertas_criticas: List[str]
    requiere_validacion_ingeniero: bool = True
    latencia_agente_s: float
    traza_herramientas: List[Dict[str, Any]] = Field(default_factory=list)
