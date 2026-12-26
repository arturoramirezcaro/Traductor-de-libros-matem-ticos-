"""Pruebas de regresión: el pipeline no debe perder contenido sin avisar."""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pipeline


def respuesta(texto, motivo="STOP"):
    return types.SimpleNamespace(text=texto, candidates=[types.SimpleNamespace(finish_reason=motivo)])


class ConCarpeta(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.logs = []
        parche = mock.patch.object(pipeline, "log", lambda msg="", **_: self.logs.append(msg))
        parche.start()
        self.addCleanup(parche.stop)


class ExtraccionParcial(ConCarpeta):
    def extraer(self, **opciones):
        """Ejecuta la extracción con un Marker simulado; devuelve los rangos que recibió."""
        rangos = []

        class ConfigParser:
            def __init__(self, opts):
                self.opts = opts
                rangos.append(opts.get("page_range"))

            def get_converter_cls(self):
                return lambda **_: lambda _pdf: f"paginas {self.opts.get('page_range')}"

            generate_config_dict = get_processors = get_renderer = lambda self: None

        parser = types.ModuleType("marker.config.parser")
        parser.ConfigParser = ConfigParser
        output = types.ModuleType("marker.output")
        output.text_from_rendered = lambda r: (r, None, {})
        modulos = {
            "marker": types.ModuleType("marker"),
            "marker.config": types.ModuleType("marker.config"),
            "marker.config.parser": parser,
            "marker.output": output,
        }
        with mock.patch.dict(sys.modules, modulos), mock.patch.object(pipeline, "get_pdf_page_count", return_value=10):
            pipeline.extract_chapter_with_marker({}, Path("cap1.pdf"), self.out, **opciones)
        return rangos

    def test_parcial_no_sustituye_al_capitulo_completo(self):
        self.assertEqual(self.extraer(max_pages=2), ["0-1"])
        self.assertEqual(self.extraer(max_pages=2), [])
        self.assertEqual(self.extraer(), [None])
        self.assertEqual(self.extraer(), [])

    def test_completa_no_se_pierde_por_una_prueba_parcial(self):
        self.extraer()
        self.assertEqual(self.extraer(max_pages=2), [])
        self.assertEqual(self.extraer(max_pages=2, force=True), ["0-1"])
        self.assertEqual(self.extraer(), [None])

    def test_max_pages_mayor_que_el_pdf_es_completo(self):
        self.assertEqual(self.extraer(max_pages=50), [None])
        self.assertIsNone(pipeline.cached_page_range(self.out, "cap1"))

    def test_transcripcion_sin_metadatos_se_reutiliza(self):
        pipeline.atomic_write_text(self.out / "en" / "cap1.md", "texto")
        self.assertEqual(self.extraer(), [])

    def test_main_carga_marker_si_la_transcripcion_es_parcial(self):
        self.extraer(max_pages=2)
        (self.out / "cap1.pdf").touch()
        argv = ["pipeline.py", "--input-dir", str(self.out), "--output-dir", str(self.out), "--step", "extract"]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(pipeline, "load_dotenv", None),
            mock.patch.object(pipeline, "create_marker_models", return_value={}) as crear,
            mock.patch.object(pipeline, "extract_chapter_with_marker"),
        ):
            self.assertEqual(pipeline.main(), 0)
        crear.assert_called_once()


class TraduccionIncompleta(ConCarpeta):
    def traducir(self, en, resp):
        pipeline.atomic_write_text(self.out / "en" / "cap1.md", en)
        with mock.patch.object(pipeline, "generate_content_safe", return_value=resp) as api:
            try:
                pipeline.translate_chapter(None, "cap1", self.out, "modelo", "")
            finally:
                self.llamadas = api.call_count

    def test_respuesta_cortada_no_se_guarda_ni_se_reintenta(self):
        for motivo in ("MAX_TOKENS", "RECITATION", types.SimpleNamespace(name="MAX_TOKENS")):
            with self.subTest(motivo=motivo):
                with self.assertRaisesRegex(RuntimeError, "incompleta"):
                    self.traducir("Some text.", respuesta("Texto cor", motivo))
                self.assertEqual(self.llamadas, 1)
                self.assertEqual(list(self.out.rglob("es_batch_*.md")), [])
                self.assertFalse((self.out / "cap1_es.md").exists())

    def test_respuesta_completa(self):
        self.traducir("Let $x$ be.", respuesta("Sea $x$.", types.SimpleNamespace(name="STOP")))
        self.assertTrue(any("[OK]" in m for m in self.logs))

    def test_avisa_si_falta_texto_o_formulas(self):
        self.traducir("Let $x$ and $y$ be. " + "Long paragraph. " * 50, respuesta("Sea $x$."))
        texto = "\n".join(self.logs)
        self.assertIn("sospechosamente corta", texto)
        self.assertIn("EN=2, ES=1", texto)
        self.assertNotIn("[OK]", texto)


class Notas(unittest.TestCase):
    def test_conserva_notas_del_autor(self):
        es = "Es insesgado (Nota: requiere rango completo)."
        self.assertEqual(pipeline.normalize_markdown_latex(es), es)
        en = "It is unbiased (Note: requires full rank)."
        self.assertEqual(pipeline.strip_translator_notes(es, en), es)
        self.assertEqual(pipeline.compare_translation(en, es), [])

    def test_quita_solo_notas_del_traductor(self):
        es = "Texto *(Nota del traductor: f(x) se conserva)* final."
        self.assertEqual(pipeline.strip_translator_notes(es, "Text end."), "Texto final.")
        self.assertEqual(pipeline.strip_translator_notes(es, "Text (Translator's note: x) end."), es)

    def test_avisa_de_nota_ambigua(self):
        self.assertTrue(pipeline.compare_translation("Text.", "Texto (Nota: fórmula conservada)."))


class Tablas(unittest.TestCase):
    def filas(self, fila, cabecera="| A | B | C |"):
        texto = f"{cabecera}\n|---|---|---|\n{fila}"
        salida = pipeline.normalize_markdown_latex(texto)
        self.assertEqual(pipeline.normalize_markdown_latex(salida), salida)
        return salida.splitlines()

    def test_barras_que_no_separan_celdas(self):
        for celda in ("$P(A|B)$", r"$P(A\|B)$", "$|x|$", "$$|x|$$", "`a|b`", r"a \| b"):
            with self.subTest(celda=celda):
                fila = f"| uno | {celda} | 0.5 |"
                self.assertEqual(self.filas(fila)[2], fila)

    def test_barra_en_cabecera_y_al_final(self):
        cabecera = "| A | $P(A|B)$ | $|x|$ |"
        self.assertEqual(self.filas("| 1 | 2 | 3 |", cabecera)[0], cabecera)
        self.assertEqual(self.filas("| 1 | 2 | $|x|$")[2], "| 1 | 2 | $|x|$ |")

    def test_importes_en_dolares(self):
        for fila in ("| $5 | $6 | x |", "| $5 | $x$ | y |", "| a | $5 | $x$ |"):
            with self.subTest(fila=fila):
                self.assertEqual(self.filas(fila)[2].count(" | "), 2)

    def test_celdas_vacias_y_sobrantes(self):
        self.assertEqual(self.filas("| 1 |  | 3 |")[2], "| 1 |  | 3 |")
        self.assertEqual(self.filas("| 1 | 2 |")[2], "| 1 | 2 |  |")
        self.assertEqual(self.filas("| 1 | 2 | 3 | 4 |")[2], r"| 1 | 2 | 3 \| 4 |")


if __name__ == "__main__":
    unittest.main()
