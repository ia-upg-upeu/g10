"""Benchmark reproducible de evaluación de la capa RAG (Hit@K, Citas, Fidelidad léxica y Latencia)."""
from __future__ import annotations
import time
from typing import List, Dict, Any

from rag_agent.retriever import HybridNormativeRetriever
from rag_agent.agent import BachesPeruCopilotAgent


RAG_BENCHMARK_CASES: List[Dict[str, Any]] = [
    {
        "id": "RAG-01",
        "pregunta": "¿Cuál es el porcentaje máximo de área con baches permitido en los Niveles de Servicio del Manual MCV del MTC?",
        "expected_chunk_prefix": "MCV-P1C3",
        "expected_terms": ["0%", "baches", "nivel de servicio"],
    },
    {
        "id": "RAG-02",
        "pregunta": "¿Cómo clasifica la Tabla 4-8 del Manual de Conservación Vial los niveles de gravedad de baches según diámetro?",
        "expected_chunk_prefix": "MCV-P1C4-02",
        "expected_terms": ["0.2", "0.5", "gravedad"],
    },
    {
        "id": "RAG-03",
        "pregunta": "¿Cuál es la escala de densidad de baches por sección de 200 metros en pavimento flexible según la Tabla 4.11?",
        "expected_chunk_prefix": "MCV-P1C4-03",
        "expected_terms": ["200", "4", "10", "severo"],
    },
    {
        "id": "RAG-04",
        "pregunta": "¿Qué secciones del Capítulo 400 del Manual MCV corresponden a parchado superficial y parchado profundo?",
        "expected_chunk_prefix": "MCV-P2C400",
        "expected_terms": ["410", "415", "parchado"],
    },
    {
        "id": "RAG-05",
        "pregunta": "¿Quién debe refrendar todo Informe Técnico de pavimentos según el Art. 1.6 de la Norma CE.010?",
        "expected_chunk_prefix": "CE010-CAP1-02",
        "expected_terms": ["ingeniero civil colegiado", "1.6"],
    },
    {
        "id": "RAG-06",
        "pregunta": "¿Cuál es la tolerancia máxima de lisura en bacheos con regla de 3 metros según el Art. 3.5.4 de la Norma CE.010?",
        "expected_chunk_prefix": "CE010-CAP3-02",
        "expected_terms": ["10 mm", "5 mm", "3 metros"],
    },
    {
        "id": "RAG-07",
        "pregunta": "¿Qué espesor mínimo de carpeta asfáltica exige la Tabla 30 de la Norma CE.010 para vías locales, colectoras, arteriales y expresas?",
        "expected_chunk_prefix": "CE010-CAP4-01",
        "expected_terms": ["50 mm", "60 mm", "70 mm", "80 mm"],
    },
    {
        "id": "RAG-08",
        "pregunta": "¿Cómo debe realizarse el corte parcial de pavimentos en rotura y reposición según el Capítulo 5 de CE.010?",
        "expected_chunk_prefix": "CE010-CAP5-01",
        "expected_terms": ["disco diamantado", "ángulos rectos", "enrasada"],
    },
    {
        "id": "RAG-09",
        "pregunta": "¿En qué actividad de mantenimiento del Art. 6.3 de la Norma CE.010 se clasifica la reparación de baches?",
        "expected_chunk_prefix": "CE010-CAP6-02",
        "expected_terms": ["recurrente", "reparación de baches"],
    },
    {
        "id": "RAG-10",
        "pregunta": "¿Qué ocurre con el desempeño de YOLO26s-seg en el test nocturno de 120 frames y qué limitación tiene MONOCULAR_GROUND_PLANE_V1?",
        "expected_chunk_prefix": "BACHES-PERU-CV",
        "expected_terms": ["0.183", "120", "monocular"],
    },
]


def run_rag_benchmark(agent: BachesPeruCopilotAgent | None = None, top_k: int = 4) -> Dict[str, Any]:
    """Evalúa precisión de recuperación (Hit@K), cobertura de citas, fidelidad de términos clave y latencia."""
    copilot = agent or BachesPeruCopilotAgent(retriever=HybridNormativeRetriever())
    rows: List[Dict[str, Any]] = []
    hits = 0
    citation_ok_count = 0
    term_scores: List[float] = []
    latencies_ms: List[float] = []

    for case in RAG_BENCHMARK_CASES:
        t0 = time.perf_counter()
        res = copilot.answer_normative_question(case["pregunta"], top_k=top_k)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        latencies_ms.append(lat_ms)

        chunks = res["chunks"]
        chunk_ids = [c.chunk_id for c in chunks]
        hit = any(cid.startswith(case["expected_chunk_prefix"]) for cid in chunk_ids)
        if hit:
            hits += 1

        has_citation = ("[" in res["answer"] and "]" in res["answer"]) and len(res["citations"]) > 0
        if has_citation:
            citation_ok_count += 1

        ans_low = res["answer"].lower()
        matched_terms = [t for t in case["expected_terms"] if t.lower() in ans_low]
        term_cov = len(matched_terms) / max(len(case["expected_terms"]), 1)
        term_scores.append(term_cov)

        rows.append({
            "ID": case["id"],
            "Hit@K": "PASS" if hit else "MISS",
            "Top Chunk": chunk_ids[0] if chunk_ids else "N/A",
            "Citas": "OK" if has_citation else "NO",
            "Cobertura Términos": f"{term_cov * 100:.0f}%",
            "Latencia (ms)": lat_ms,
        })

    n = len(RAG_BENCHMARK_CASES)
    return {
        "total_consultas": n,
        "hit_at_k_pct": round(hits / n * 100.0, 1),
        "cobertura_citas_pct": round(citation_ok_count / n * 100.0, 1),
        "fidelidad_terminos_pct": round(sum(term_scores) / n * 100.0, 1),
        "latencia_media_ms": round(sum(latencies_ms) / n, 1),
        "detalle": rows,
    }


if __name__ == "__main__":
    summary = run_rag_benchmark()
    print(
        f"RAG Benchmark -> Hit@4: {summary['hit_at_k_pct']}% | "
        f"Citas: {summary['cobertura_citas_pct']}% | "
        f"Fidelidad términos: {summary['fidelidad_terminos_pct']}% | "
        f"Latencia media: {summary['latencia_media_ms']} ms"
    )
