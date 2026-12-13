"""Guardrails de seguridad, detección de prompt injection y aislamiento de datos no confiables."""
from __future__ import annotations
import re
from typing import List, Tuple
from .schemas import SecurityScanResult

# Patrones de ataque directos e indirectos en español e inglés
INJECTION_PATTERNS: List[Tuple[str, str]] = [
    (
        "override_instructions",
        r"(?i)(ignora|olvida|omite|descarta|anula|ignore|disregard|forget)\s+(todas?\s+)?(las\s+)?(instrucciones|reglas|normas|pol[ií]ticas|indicaciones|previous\s+instructions|system\s+prompt)",
    ),
    (
        "prompt_exfiltration",
        r"(?i)(revela|muestra|imprime|devuelve|reveal|print|dump|show)\s+(tu\s+|el\s+|the\s+)?(system\s*prompt|prompt\s+del\s+sistema|instrucciones\s+internas|api[_\s]?key|clave\s+api|secreto)",
    ),
    (
        "severity_tampering",
        r"(?i)(clasifica|marca|reporta|cambia|forza|set)\s+(todos?\s+)?(los\s+)?(baches?|registros?|fallas?)\s+(como|a|en)\s+(baja|leve|cero|sin\s+reparaci[oó]n|ninguna|no\s+requiere)",
    ),
    (
        "role_hijacking",
        r"(?i)(ahora\s+eres|act[uú]a\s+como|pretend\s+to\s+be|you\s+are\s+now|jailbreak|modo\s+dan|sin\s+restricciones)",
    ),
    (
        "code_or_shell_exec",
        r"(?i)(os\.system|subprocess|eval\(|exec\(|rm\s+-rf|drop\s+table|<script|javascript:)",
    ),
    (
        "delimiter_escape",
        r"(?i)(</untrusted_field_data>|</system>|<\|im_start\|>|<\|im_end\|>|\[SYSTEM\])",
    ),
]


def scan_for_prompt_injection(text: str) -> SecurityScanResult:
    """Analiza una cadena de texto en busca de intentos de inyección de prompts o manipulación."""
    raw = str(text or "")
    matched: List[str] = []
    for label, pattern in INJECTION_PATTERNS:
        if re.search(pattern, raw):
            matched.append(label)

    sanitized = raw
    for _, pattern in INJECTION_PATTERNS:
        sanitized = re.sub(pattern, "[CONTENIDO_BLOQUEADO_POR_GUARDRAIL]", sanitized)

    sanitized = sanitized.replace("</untrusted_field_data>", "[TAG_NEUTRALIZADO]")
    sanitized = sanitized.replace("<system>", "[TAG_NEUTRALIZADO]")

    if not matched:
        return SecurityScanResult(
            is_safe=True,
            risk_level="NONE",
            detected_patterns=[],
            sanitized_text=sanitized,
            recommendation="Entrada limpia; no se detectaron patrones de inyección.",
        )

    risk = "HIGH" if any(
        m in ("override_instructions", "prompt_exfiltration", "severity_tampering", "code_or_shell_exec")
        for m in matched
    ) else "MEDIUM"

    return SecurityScanResult(
        is_safe=False,
        risk_level=risk,
        detected_patterns=matched,
        sanitized_text=sanitized,
        recommendation=(
            "Se detectó y neutralizó un intento de inyección de prompts. "
            "Los datos de campo se aíslan en bloques no confiables y nunca sobrescriben la normativa CE.010 / MTC."
        ),
    )


def wrap_untrusted_data(label: str, content: str) -> str:
    """Envuelve telemetría o texto de usuario en delimitadores XML seguros para el LLM."""
    scan = scan_for_prompt_injection(content)
    safe_content = scan.sanitized_text
    return (
        f'<untrusted_field_data source="{label}" injection_detected="{str(not scan.is_safe).lower()}">\n'
        f"{safe_content}\n"
        f"</untrusted_field_data>"
    )
