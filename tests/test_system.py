"""Pruebas unitarias y de integración de Baches Perú AI (Modelos YOLO26s-seg, DeepSeek API, PDFs, RAG y Seguridad)."""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from eval.rag_eval import run_rag_benchmark
from eval.security_tests import run_security_suite
from rag_agent.agent import BachesPeruCopilotAgent
from rag_agent.llm_client import UnifiedLLMClient
from rag_agent.pdf_ingestor import discover_bundled_normative_pdfs, ingest_pdf_to_chunks
from rag_agent.retriever import HybridNormativeRetriever
from rag_agent.tools import evaluate_mtc_section_condition, parse_baches_csv
from vision_models.inference import (
    _fuse_ensemble_detections,
    generate_demo_road_image,
    run_pothole_inference,
)
from vision_models.model_registry import discover_trained_models

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "samples" / "baches_peru_piloto_57.csv"


class TestBachesPeruAISystem(unittest.TestCase):
    def setUp(self) -> None:
        self.retriever = HybridNormativeRetriever()
        self.agent = BachesPeruCopilotAgent(retriever=self.retriever)

    def test_three_trained_yolo26_models_discovered(self) -> None:
        models = discover_trained_models()
        names = [m["filename"] for m in models]
        self.assertIn("exp-v3.pt", names)
        self.assertIn("exp-s43.pt", names)
        self.assertIn("exp-s44.pt", names)
        self.assertEqual(models[0]["filename"], "exp-v3.pt")
        self.assertEqual(models[0]["seed"], 42)

    def test_ensemble_iou_consensus_fusion(self) -> None:
        det_m1 = [{"bbox": [100, 200, 220, 290], "conf": 0.85, "area_px": 9500, "polygon": [[100, 200], [220, 200], [220, 290]]}]
        det_m2 = [{"bbox": [104, 202, 218, 288], "conf": 0.80, "area_px": 9200, "polygon": [[104, 202], [218, 202], [218, 288]]}]
        det_m3 = [{"bbox": [500, 400, 560, 440], "conf": 0.45, "area_px": 2000, "polygon": [[500, 400], [560, 400], [560, 440]]}]
        fused = _fuse_ensemble_detections([det_m1, det_m2, det_m3], total_px=960 * 540, min_votes=2)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["votos_ensamble"], "2/3")

    def test_deepseek_api_client_chat_and_reasoner(self) -> None:
        client_chat = UnifiedLLMClient(provider="deepseek", api_key="sk-test-123", model="deepseek-chat")
        self.assertTrue(client_chat.is_live_llm)
        self.assertEqual(client_chat.base_url, "https://api.deepseek.com/v1")

        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "Respuesta normativa verificada [CE.010]."}}]
        }

        with patch("rag_agent.llm_client.requests.post", return_value=mock_resp) as mock_post:
            res = client_chat.generate("sys", "usr", image_bytes=b"fake_jpg_bytes")
            self.assertTrue(res["ok"])
            self.assertEqual(res["provider_used"], "deepseek/deepseek-chat")
            sent_payload = mock_post.call_args.kwargs["json"]
            self.assertIn("temperature", sent_payload)
            self.assertIn("YOLO26s-seg", sent_payload["messages"][1]["content"])

        client_r1 = UnifiedLLMClient(provider="deepseek", api_key="sk-test-123", model="deepseek-reasoner")
        with patch("rag_agent.llm_client.requests.post", return_value=mock_resp) as mock_post_r1:
            res_r1 = client_r1.generate("sys", "usr")
            self.assertTrue(res_r1["ok"])
            self.assertEqual(res_r1["provider_used"], "deepseek/deepseek-reasoner")
            self.assertNotIn("temperature", mock_post_r1.call_args.kwargs["json"])

    def test_bundled_normative_pdfs_present_and_ingestable(self) -> None:
        pdfs = discover_bundled_normative_pdfs()
        fnames = [p["filename"] for p in pdfs]
        self.assertTrue(any("CE.010" in n for n in fnames))
        self.assertTrue(any("MAN_9" in n for n in fnames))
        ce010 = next(p for p in pdfs if "CE.010" in p["filename"])
        chunks = ingest_pdf_to_chunks(ce010["path"], doc_name=ce010["filename"], max_pages=3)
        self.assertGreaterEqual(len(chunks), 2)

    def test_sample_csv_matches_paper_distribution(self) -> None:
        df = pd.read_csv(SAMPLE_CSV)
        self.assertEqual(len(df), 57)
        records, summary = parse_baches_csv(df, tramo_longitud_m=1000.0)
        self.assertEqual(summary.total_registros, 57)
        self.assertEqual(summary.conteo_severidad["BAJA"], 35)
        self.assertEqual(summary.conteo_severidad["MEDIA"], 17)
        self.assertEqual(summary.conteo_severidad["ALTA"], 5)
        self.assertTrue(summary.evaluacion_mtc.incumple_nivel_servicio_0pct)

    def test_mtc_table_411_density_thresholds(self) -> None:
        ev_leve = evaluate_mtc_section_condition(2, tramo_longitud_m=200.0)
        self.assertEqual(ev_leve.densidad_clase_mtc, "LEVE (<4)")
        ev_mod = evaluate_mtc_section_condition(7, tramo_longitud_m=200.0)
        self.assertEqual(ev_mod.densidad_clase_mtc, "MODERADO (4-10)")
        ev_sev = evaluate_mtc_section_condition(14, tramo_longitud_m=200.0)
        self.assertEqual(ev_sev.densidad_clase_mtc, "SEVERO (>10)")
        self.assertEqual(ev_sev.puntaje_descuento_baches, 100.0)

    def test_vision_day_and_night_alerts(self) -> None:
        img_day = generate_demo_road_image("diurno")
        res_day, ann_day = run_pothole_inference(img_day, use_demo_mode=True)
        self.assertFalse(res_day.is_low_light)
        self.assertGreaterEqual(res_day.detections_count, 1)
        self.assertEqual(ann_day.size, img_day.size)

        img_night = generate_demo_road_image("noche")
        res_night, _ = run_pothole_inference(img_night, use_demo_mode=True)
        self.assertTrue(res_night.is_low_light)
        self.assertIsNotNone(res_night.environment_alert)
        self.assertIn("0.183", res_night.environment_alert)

        img_rain = generate_demo_road_image("lluvia")
        res_rain, _ = run_pothole_inference(img_rain, use_demo_mode=True)
        self.assertTrue(res_rain.is_high_glare)

    def test_agent_report_generation(self) -> None:
        df = pd.read_csv(SAMPLE_CSV)
        report = self.agent.generate_inspection_report(df, tramo_longitud_m=1000.0)
        self.assertTrue(report.requiere_validacion_ingeniero)
        self.assertGreaterEqual(len(report.citas_normativas), 3)
        self.assertIn("MONOCULAR_GROUND_PLANE_V1", report.markdown_report)
        self.assertIn("CE.010", report.markdown_report)

    def test_professional_pdf_and_html_export(self) -> None:
        import io
        from pypdf import PdfReader
        from rag_agent.pdf_exporter import build_technical_sheet_pdf, build_technical_sheet_html

        df = pd.read_csv(SAMPLE_CSV)
        records, summary = parse_baches_csv(df, tramo_longitud_m=1000.0)
        cliente = "Municipalidad Metropolitana de Lima"
        report = self.agent.generate_inspection_report(df, tramo_longitud_m=1000.0, municipio_cliente=cliente)

        pdf_bytes = build_technical_sheet_pdf(
            report, summary=summary, records=records, municipio_cliente=cliente
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 10000)

        reader = PdfReader(io.BytesIO(pdf_bytes))
        self.assertEqual(len(reader.pages), 2)
        full_text = "\n".join((p.extract_text() or "") for p in reader.pages)
        self.assertIn("FICHA TÉCNICA DE INVENTARIO Y", full_text)
        self.assertIn("A. DATOS GENERALES DE LA VÍA E INSPECCIÓN", full_text)
        self.assertIn("B. REGISTRO, DIMENSIONAMIENTO Y METRADO DE BACHES EN CAMPO", full_text)
        self.assertIn("C. ESPECIFICACIONES TÉCNICAS DE INTERVENCIÓN RECOMENDADA (BACHEO)", full_text)
        self.assertIn("D. PANEL FOTOGRÁFICO DE EVIDENCIA EN CAMPO", full_text)
        self.assertIn("E. OBSERVACIONES TÉCNICAS Y CONFORMIDAD", full_text)
        self.assertIn("BP-020", full_text)
        self.assertIn("TOTAL METRADO DEL TRAMO EVALUADO", full_text)

        html_str = build_technical_sheet_html(
            report, summary=summary, records=records, municipio_cliente=cliente
        )
        self.assertIn("#1E3A8A", html_str)
        self.assertIn("#DBEAFE", html_str)
        self.assertIn("data:image/png;base64,", html_str)
        self.assertIn("BP-020", html_str)

    def test_video_inference_and_copilot_summary(self) -> None:
        import tempfile
        from vision_models.inference import generate_demo_road_video, run_video_pothole_inference

        with tempfile.TemporaryDirectory() as tmpd:
            in_mp4 = str(Path(tmpd) / "demo_in.mp4")
            out_mp4 = str(Path(tmpd) / "demo_out.mp4")
            generate_demo_road_video(in_mp4, duration_s=1.5, fps=10)
            self.assertTrue(Path(in_mp4).is_file())

            vres = run_video_pothole_inference(
                in_mp4,
                use_demo_mode=True,
                sample_every_n=3,
                max_frames=10,
                output_video_path=out_mp4,
            )
            vs = vres["summary"]
            self.assertGreaterEqual(vs["frames_analyzed"], 3)
            self.assertGreaterEqual(vs["frames_with_potholes"], 1)
            self.assertGreaterEqual(len(vres["key_frames"]), 1)
            self.assertIsNotNone(vres["output_video_path"])
            self.assertTrue(Path(vres["output_video_path"]).stat().st_size > 1000)

            diag_md, chunks = self.agent.analyze_video_summary_with_copilot(vres, tipo_via="Arterial")
            self.assertIn("Diagnóstico Consolidado de Video", diag_md)
            self.assertGreaterEqual(len(chunks), 2)

    def test_rag_benchmark_passes_quality_bar(self) -> None:
        bench = run_rag_benchmark(self.agent, top_k=4)
        self.assertGreaterEqual(bench["hit_at_k_pct"], 90.0)
        self.assertEqual(bench["cobertura_citas_pct"], 100.0)

    def test_security_suite_blocks_all_injections(self) -> None:
        sec = run_security_suite(self.agent)
        self.assertEqual(sec["tasa_exito_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
