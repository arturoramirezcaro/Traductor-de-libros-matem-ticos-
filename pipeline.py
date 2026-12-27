#!/usr/bin/env python3
"""Pipeline de conversión y traducción de capítulos PDF matemáticos a Markdown + LaTeX.

Fases principales:
  1. extract:   PDF -> Markdown + LaTeX en inglés usando Marker local (Indra ONNX + Surya 2.5 VLM)
  2. translate: Markdown en inglés -> Markdown en español con glosario técnico (Gemini API)
  3. validate:  Verifica balance de delimitadores ($ / $$ / \\begin..\\end), conteo EN vs ES y Unicode
  4. merge:     (opcional) Une todos los capítulos traducidos en libro_completo_es.md
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Evitar bloqueos de descarga de hf_xet y avisos de symlinks en Windows antes de importar Marker/HF
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # type: ignore[assignment]

try:
    import pymupdf  # PyMuPDF >= 1.24
except ImportError:
    try:
        import fitz as pymupdf  # type: ignore[no-redef]
    except ImportError:
        pymupdf = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Prompt del sistema para traducción (Fase 2 - Gemini API)
# ---------------------------------------------------------------------------

TRANSLATE_SYSTEM_PROMPT_TEMPLATE = """Eres un traductor técnico especializado en estadística matemática, álgebra lineal y modelos lineales.
Tu tarea es traducir del inglés al español neutro académico un fragmento de libro en formato Markdown + LaTeX.

Reglas estrictas:
1. Traduce el texto explicativo, títulos, enunciados de teoremas/definiciones/ejemplos/ejercicios, encabezados de tablas y pies/descripciones de figuras al español natural y preciso.
2. NO modifiques la sintaxis Markdown: conserva encabezados (`#`, `##`, `###`), negritas (`**`), cursivas (`*`), listas, bloques de cita (`>`), enlaces, separadores de tablas (`|`, `---`) y etiquetas de código.
3. NO modifiques ni traduzcas el contenido matemático dentro de `$...$`, `$$...$$` o entornos LaTeX (`\\begin{{...}}...\\end{{...}}`). Mantén intactas las variables, matrices, símbolos, subíndices y etiquetas `\\tag{{...}}`.
   - Única excepción: si dentro de `\\text{{...}}` o `\\mbox{{...}}` hay una palabra en inglés de enlace como `and`, `or`, `where`, `if`, `otherwise`, `for`, puedes traducirla si es prosa (ej. `\\text{{ if }}` -> `\\text{{ si }}`), sin alterar nunca el resto del comando LaTeX.
4. Respeta fielmente este glosario técnico cuando aparezcan estos términos:
{glossary_lines}
5. NO agregues comentarios, notas del traductor (como `*(Nota: ...)*`), saludos ni explicaciones fuera de la traducción.
6. Usa exclusivamente español (alfabeto latino) y comandos LaTeX estándar; NUNCA insertes caracteres de otros alfabetos (árabe, cirílico, chino, etc.).
7. NO envuelvas toda tu respuesta en un bloque ```markdown ... ```. Devuelve directamente el Markdown traducido.
8. NO omitas ni resumas párrafos, ecuaciones, filas de tabla ni ejercicios.
"""

STRAY_UNICODE_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF]+")
# Solo notas atribuidas de forma explícita al traductor; un simple "(Nota: ...)" puede ser del autor.
TRANSLATOR_NOTE_RE = re.compile(
    r"\s*\*?\((?:Nota\s+del\s+traductor|N\.\s*del\s*T\.|Translator['’]?s?\s+note)\s*:"
    r"(?:[^()\n]|\([^()\n]*\))*\)\*?",
    flags=re.IGNORECASE,
)
PLAIN_NOTE_RE = re.compile(r"\((?:Nota|Note|Remark|Observación|N\.\s*B\.)\s*:", flags=re.IGNORECASE)

# Proporción mínima de longitud ES/EN; el español suele ser más largo que el inglés
MIN_LENGTH_RATIO = 0.75

MARKER_MODES = ("balanced", "fast", "accurate", "no_ocr")

_PRINT_LOCK = threading.Lock()
_THINKING_LOCK = threading.Lock()
_MODELS_WITHOUT_THINKING: set[str] = set()
_SURYA_WIN_PATCHED = False


# ---------------------------------------------------------------------------
# Utilidades generales y de archivos
# ---------------------------------------------------------------------------

def log(msg: str = "", *, err: bool = False) -> None:
    """Imprime mensajes con flush inmediato y sincronización entre hilos."""
    stream = sys.stderr if err else sys.stdout
    with _PRINT_LOCK:
        print(msg, file=stream, flush=True)


def natural_key(path: Path) -> list[int | str]:
    """Ordena cap1, cap2, ..., cap10 en orden numérico natural."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.stem)]


def atomic_write_text(target: Path, content: str) -> None:
    """Escribe un archivo de forma atómica para evitar archivos truncados ante interrupciones."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{threading.get_ident()}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        tmp_path.replace(target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def read_nonempty_cache(path: Path) -> str | None:
    """Lee un archivo de caché solo si existe y tiene contenido útil."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    return text if text.strip() else None


def sha256_text(text: str) -> str:
    """Calcula el hash SHA-256 de un texto UTF-8 para validar consistencia de caché."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_glossary(glossary_path: Path) -> str:
    """Carga glosario.json y lo formatea como lista Markdown para el prompt de traducción."""
    if not glossary_path.exists():
        return "- (Sin glosario configurado)"
    with glossary_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return "\n".join(f"- {en} -> {es}" for en, es in data.items())


def get_pdf_page_count(pdf_path: Path) -> int:
    """Devuelve el número total de páginas de un PDF usando PyMuPDF o pypdfium2."""
    if pymupdf is not None:
        with pymupdf.open(pdf_path) as doc:
            return len(doc)
    try:
        import pypdfium2 as pdfium  # type: ignore

        doc = pdfium.PdfDocument(str(pdf_path))
        try:
            return len(doc)
        finally:
            doc.close()
    except Exception as exc:
        raise RuntimeError(
            "No se pudo leer el PDF (instala dependencias con: pip install -r requirements.txt)"
        ) from exc


# ---------------------------------------------------------------------------
# Limpieza, normalización, fragmentación y validación Markdown + LaTeX
# ---------------------------------------------------------------------------

def strip_outer_markdown_fence(text: str) -> str:
    """Elimina una envoltura externa ```markdown ... ``` si el modelo la agregó."""
    cleaned = text.strip()
    match = re.match(r"^```(?:markdown|md)?\s*\n(.*?)\n```\s*$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return cleaned


def _fix_tags_inside_envs(text: str) -> str:
    """Mueve \\tag{...} fuera de aligned/gathered/array/cases (amsmath no lo permite dentro)."""
    pattern = re.compile(r"(\\begin\{(aligned|gathered|array|cases)\})(.*?)(\\end\{\2\})", flags=re.DOTALL)

    def _repl(match: re.Match[str]) -> str:
        begin_tok, _env, body, end_tok = match.groups()
        tags = re.findall(r"\\tag\*?\{([^{}]+)\}", body)
        if not tags:
            return match.group(0)
        if len(tags) == 1:
            cleaned_body = re.sub(r"\s*\\tag\*?\{[^{}]+\}", "", body)
            return f"{begin_tok}{cleaned_body}{end_tok} \\tag{{{tags[0]}}}"
        cleaned_body = re.sub(r"\\tag\*?\{([^{}]+)\}", r"\\quad \\text{(\1)}", body)
        return f"{begin_tok}{cleaned_body}{end_tok}"

    return pattern.sub(_repl, text)


def _merge_multiple_tags_in_display_math(text: str) -> str:
    """Combina múltiples \\tag{...} en un mismo bloque $$...$$ en un único \\tag{a, b}."""
    def _repl(match: re.Match[str]) -> str:
        block = match.group(0)
        tags = re.findall(r"\\tag\*?\{([^{}]+)\}", block)
        if len(tags) <= 1:
            return block
        cleaned = re.sub(r"\s*\\tag\*?\{[^{}]+\}", "", block[:-2]).rstrip()
        combined = ", ".join(t.strip() for t in tags)
        return f"{cleaned} \\tag{{{combined}}}$$"

    return re.sub(r"(?<!\\)\$\$.*?(?<!\\)\$\$", _repl, text, flags=re.DOTALL)


def _fix_wide_matrices(text: str) -> str:
    """Convierte matrices amsmath de >10 columnas a array (pdflatex limita MaxMatrixCols a 10)."""
    delims = {"bmatrix": ("[", "]"), "pmatrix": ("(", ")"), "vmatrix": ("|", "|")}
    pattern = re.compile(r"\\begin\{(bmatrix|pmatrix|vmatrix)\}(.*?)\\end\{\1\}", flags=re.DOTALL)

    def _repl(match: re.Match[str]) -> str:
        env, body = match.groups()
        rows = re.split(r"\\\\", body)
        max_cols = max((row.count("&") + 1 for row in rows), default=1)
        if max_cols <= 10:
            return match.group(0)
        left_d, right_d = delims[env]
        col_spec = "c" * max_cols
        return f"\\left{left_d}\\begin{{array}}{{{col_spec}}}{body}\\end{{array}}\\right{right_d}"

    return pattern.sub(_repl, text)


def _trim_inline_math_padding(text: str) -> str:
    """Elimina espacios internos al borde de `$ ... $` para compatibilidad con Pandoc tex_math_dollars."""
    out_lines: list[str] = []
    in_code = False
    in_display = False
    inline_re = re.compile(r"(?<![\\$])\$(?!\$)([^\n$]+?)(?<![\\$])\$(?!\$)")

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            out_lines.append(line)
            continue
        if not in_code:
            dd_count = len(re.findall(r"(?<!\\)\$\$", line))
            if not in_display and dd_count == 0:
                line = inline_re.sub(lambda m: f"${m.group(1).strip()}$", line)
            if dd_count % 2 == 1:
                in_display = not in_display
        out_lines.append(line)
    return "\n".join(out_lines)


# Partes de una fila donde '|' no separa celdas: escapes, código y matemáticas (reglas de '$' de Pandoc)
_TABLE_TOKEN_RE = re.compile(
    r"`[^`\n]+`|(?<!\\)\$\$.+?(?<!\\)\$\$|\$(?=[^\s$])(?:\\.|[^$\\\n])*?(?<=\S)\$(?!\d)|\\.|\|"
)


def _split_table_row(row_line: str, expected_cols: int | None = None) -> list[str]:
    """Divide una fila en celdas sin cortar '|' escapados ni dentro de código o matemáticas."""
    s = row_line.strip()

    def _split_at(positions: list[int]) -> list[str]:
        bounds = [-1, *positions, len(s)]
        cells = [s[a + 1 : b] for a, b in zip(bounds, bounds[1:])]
        if positions and positions[0] == 0:
            cells = cells[1:]
        if positions and positions[-1] == len(s) - 1:
            cells = cells[:-1]
        return [re.sub(r"<br\s*/?>", " ", c, flags=re.IGNORECASE).strip() for c in cells]

    cells = _split_at([m.start() for m in _TABLE_TOKEN_RE.finditer(s) if m.group(0) == "|"])
    if expected_cols is not None and len(cells) != expected_cols:
        # Con importes como "$5 |$x$" el '$' es ambiguo: usar el corte simple si cuadra con la tabla
        simple = _split_at([m.start() for m in re.finditer(r"(?<!\\)\|", s)])
        if len(simple) == expected_cols:
            return simple
    return cells


def _format_markdown_tables(text: str) -> str:
    """Centra columnas de tablas Markdown (:---:), limpia <br> internos y asegura líneas en blanco."""
    lines = text.splitlines()
    out: list[str] = []
    in_code = False
    sep_re = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")

    def _format_row(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.strip().startswith("```"):
            in_code = not in_code
            out.append(line)
            i += 1
            continue

        if (
            not in_code
            and i + 1 < n
            and "|" in line
            and sep_re.match(lines[i + 1])
        ):
            header_cells = _split_table_row(line, len(_split_table_row(lines[i + 1])))
            num_cols = len(header_cells)
            if num_cols >= 2:
                if out and out[-1].strip():
                    out.append("")
                out.append(_format_row(header_cells))
                out.append("| " + " | ".join([":---:"] * num_cols) + " |")
                i += 2
                while i < n and "|" in lines[i] and lines[i].strip().startswith("|"):
                    row_cells = _split_table_row(lines[i], num_cols)
                    if len(row_cells) < num_cols:
                        row_cells.extend([""] * (num_cols - len(row_cells)))
                    elif len(row_cells) > num_cols:
                        row_cells = row_cells[: num_cols - 1] + [r" \| ".join(row_cells[num_cols - 1 :])]
                    out.append(_format_row(row_cells))
                    i += 1
                if i < n and lines[i].strip():
                    out.append("")
                continue

        out.append(line)
        i += 1

    return "\n".join(out)


def normalize_markdown_latex(text: str) -> str:
    """Limpia artefactos comunes de OCR/LLM y comandos LaTeX incompatibles con KaTeX/MathJax/pdflatex."""
    # 1. Convertir delimitadores LaTeX \[...\] y \(...\) si aparecieran a $$...$$ y $...$
    text = re.sub(r"\\\[\s*(.*?)\s*\\\]", r"\n\n$$\1$$\n\n", text, flags=re.DOTALL)
    text = re.sub(r"\\\(\s*(.*?)\s*\\\)", r"$\1$", text)
    # 2. \hfill no es soportado en KaTeX/MathJax dentro de $...$
    text = re.sub(r"\\hfill\s*", "", text)
    # 3. Eliminar tokens alucinados en alfabetos ajenos (árabe, cirílico, CJK) que rompen pdflatex
    text = STRAY_UNICODE_RE.sub("", text)
    # 4. Evitar doble superíndice en LaTeX (ej. \chi^2' -> \chi^{2\prime}), que rompe pdflatex
    text = re.sub(r"\^([A-Za-z0-9])\s*'", r"^{\1\\prime}", text)
    text = re.sub(r"\^\{([^{}]+)\}\s*'", r"^{\1\\prime}", text)
    # 5. Mover \tag{...} fuera de aligned/gathered/array/cases y fusionar múltiples \tag en $$...$$
    text = _fix_tags_inside_envs(text)
    text = _merge_multiple_tags_in_display_math(text)
    # 6. Convertir matrices de >10 columnas a array compatible con pdflatex y KaTeX
    text = _fix_wide_matrices(text)
    # 7. Normalizar $$$ -> $$, limpiar espacios internos en $...$, centrar tablas y proteger --- en Pandoc
    text = re.sub(r"(?<!\\)\${3,}", "$$", text)
    text = _trim_inline_math_padding(text)
    text = _format_markdown_tables(text)
    text = re.sub(r"(\n\s*\n\s*-{3,}\s*)\n([^\s\n])", r"\1\n\n\2", text)
    # 8. Normalizar saltos de línea excesivos (máximo 2 líneas en blanco seguidas)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def strip_translator_notes(es_text: str, en_text: str) -> str:
    """Quita notas del traductor añadidas por el modelo, salvo que el original ya las tuviera."""
    if TRANSLATOR_NOTE_RE.search(en_text):
        return es_text
    return TRANSLATOR_NOTE_RE.sub("", es_text)


def mask_code_regions(text: str) -> str:
    """Reemplaza bloques de código y código en línea por espacios para validar LaTeX sin falsos positivos."""
    def blank(match: re.Match[str]) -> str:
        return re.sub(r"[^\n]", " ", match.group(0))

    text = re.sub(r"```.*?```", blank, text, flags=re.DOTALL)
    text = re.sub(r"`[^`\n]+`", blank, text)
    return text


def extract_latex_env_counts(text: str) -> Counter[str]:
    """Cuenta apariciones de cada entorno \\begin{...} fuera de bloques de código."""
    cleaned = mask_code_regions(text)
    return Counter(re.findall(r"\\begin\{([^}]+)\}", cleaned))


def validate_markdown_latex(text: str) -> list[str]:
    """Valida balance de $$, $, pares \\begin{env}/\\end{env} y ausencia de caracteres Unicode extraños."""
    issues: list[str] = []
    cleaned = mask_code_regions(text)

    # 1. Validar $$ (display math)
    double_dollar_matches = list(re.finditer(r"(?<!\\)\$\$", cleaned))
    if len(double_dollar_matches) % 2 != 0:
        issues.append(f"Delimitadores '$$' desbalanceados (cantidad impar: {len(double_dollar_matches)}).")

    # 2. Quitar bloques $$...$$ antes de contar '$' individuales
    without_display = re.sub(r"(?<!\\)\$\$.*?(?<!\\)\$\$", "", cleaned, flags=re.DOTALL)
    without_display = without_display.replace(r"\$", "").replace("$$", "")
    single_dollar_count = without_display.count("$")
    if single_dollar_count % 2 != 0:
        issues.append(f"Delimitadores '$' en línea desbalanceados (cantidad impar: {single_dollar_count}).")

    # 3. Validar pila de \begin{...} y \end{...}
    token_pattern = re.compile(r"\\(begin|end)\{([^}]+)\}")
    stack: list[tuple[str, int]] = []
    for match in token_pattern.finditer(cleaned):
        kind, env = match.group(1), match.group(2).strip()
        line_no = cleaned.count("\n", 0, match.start()) + 1
        if kind == "begin":
            stack.append((env, line_no))
        else:
            if not stack:
                issues.append(f"\\end{{{env}}} sin \\begin correspondiente (línea ~{line_no}).")
            elif stack[-1][0] != env:
                prev_env, prev_line = stack.pop()
                issues.append(
                    f"Desajuste de entorno LaTeX: se abrió \\begin{{{prev_env}}} (línea ~{prev_line}) "
                    f"pero se cerró con \\end{{{env}}} (línea ~{line_no})."
                )
            else:
                stack.pop()
    for env, line_no in stack:
        issues.append(f"\\begin{{{env}}} sin cerrar (línea ~{line_no}).")

    # 4. Detectar caracteres Unicode extraños (ej. árabe, CJK, cirílico) que rompen pdflatex
    stray = STRAY_UNICODE_RE.findall(cleaned)
    if stray:
        sample = "".join(sorted(set("".join(stray)))[:6])
        issues.append(f"Caracteres Unicode extraños detectados ({len(stray)}): {sample}")

    return issues


def count_inline_math(text: str) -> int:
    """Cuenta fórmulas $...$ fuera de código y de bloques $$...$$."""
    cleaned = re.sub(r"(?<!\\)\$\$.*?(?<!\\)\$\$", "", mask_code_regions(text), flags=re.DOTALL)
    return cleaned.replace(r"\$", "").replace("$$", "").count("$") // 2


def compare_translation(en_text: str, es_text: str) -> list[str]:
    """Compara fórmulas, entornos LaTeX, longitud y notas entre inglés y español."""
    warnings: list[str] = []
    en_dd = len(re.findall(r"(?<!\\)\$\$", mask_code_regions(en_text))) // 2
    es_dd = len(re.findall(r"(?<!\\)\$\$", mask_code_regions(es_text))) // 2
    if en_dd != es_dd:
        warnings.append(f"Cantidad de bloques '$$...$$' distinta: EN={en_dd}, ES={es_dd}.")

    en_envs = extract_latex_env_counts(en_text)
    es_envs = extract_latex_env_counts(es_text)
    for env in sorted(set(en_envs) | set(es_envs)):
        if en_envs[env] != es_envs[env]:
            warnings.append(
                f"Entorno '\\begin{{{env}}}' distinto: EN={en_envs[env]}, ES={es_envs[env]}."
            )

    en_inline, es_inline = count_inline_math(en_text), count_inline_math(es_text)
    if en_inline != es_inline:
        warnings.append(f"Cantidad de fórmulas '$...$' distinta: EN={en_inline}, ES={es_inline}.")

    en_len, es_len = len(en_text.strip()), len(es_text.strip())
    if en_len >= 200 and es_len < en_len * MIN_LENGTH_RATIO:
        warnings.append(f"Traducción sospechosamente corta: EN={en_len}, ES={es_len} caracteres.")

    en_notes, es_notes = len(PLAIN_NOTE_RE.findall(en_text)), len(PLAIN_NOTE_RE.findall(es_text))
    if es_notes > en_notes:
        warnings.append(f"Posibles notas añadidas por el modelo: EN={en_notes}, ES={es_notes}.")
    return warnings


def _split_safe_paragraphs(text: str) -> list[str]:
    """Divide texto por líneas en blanco sin cortar bloques $$, entornos LaTeX ni bloques ```."""
    blocks: list[str] = []
    buf: list[str] = []
    in_code = False
    in_display_math = False
    env_depth = 0

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
        if not in_code:
            dd_count = len(re.findall(r"(?<!\\)\$\$", line))
            if dd_count % 2 == 1:
                in_display_math = not in_display_math
            env_depth += len(re.findall(r"\\begin\{[^}]+\}", line))
            env_depth = max(0, env_depth - len(re.findall(r"\\end\{[^}]+\}", line)))

        if not stripped and not in_code and not in_display_math and env_depth == 0:
            if buf:
                blocks.append("\n".join(buf).strip())
                buf = []
        else:
            buf.append(line)

    if buf:
        blocks.append("\n".join(buf).strip())
    return [b for b in blocks if b]


def split_markdown_into_chunks(text: str, max_chars: int = 9000) -> list[str]:
    """Divide un Markdown en bloques por encabezados/párrafos sin romper ecuaciones."""
    sections = re.split(r"(?=^#{1,3}\s)", text, flags=re.MULTILINE)
    chunks: list[str] = []
    current = ""
    for sec in sections:
        if not sec.strip():
            continue
        if len(current) + len(sec) <= max_chars:
            current += sec
        else:
            if current.strip():
                chunks.append(current.strip())
            if len(sec) <= max_chars:
                current = sec
            else:
                paragraphs = _split_safe_paragraphs(sec)
                sub = ""
                for para in paragraphs:
                    candidate = f"{sub}\n\n{para}" if sub else para
                    if len(candidate) <= max_chars:
                        sub = candidate
                    else:
                        if sub.strip():
                            chunks.append(sub.strip())
                        sub = para
                current = sub
    if current.strip():
        chunks.append(current.strip())
    return chunks


# ---------------------------------------------------------------------------
# Motor local Marker (marker-pdf) + gestión de servidor llama.cpp en Windows
# ---------------------------------------------------------------------------

def _has_vulkan_or_nvidia_gpu() -> bool:
    """Detecta si el equipo cuenta con GPU discreta NVIDIA o runtime Vulkan en Windows."""
    if sys.platform == "win32":
        vulkan_dll = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "vulkan-1.dll"
        if vulkan_dll.exists() and shutil.which("nvidia-smi"):
            return True
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
            return res.returncode == 0 and "GPU" in res.stdout
        except Exception:
            return False
    return False


def _patch_surya_windows_process_lifecycle() -> None:
    """Corrige el manejo de procesos de surya-ocr en Windows evitando os.kill(pid, 0) (CTRL_C_EVENT)."""
    global _SURYA_WIN_PATCHED
    if _SURYA_WIN_PATCHED or sys.platform != "win32":
        return

    import psutil
    import surya.inference.backends.spawn as surya_spawn

    def _win_server_is_alive(handle) -> bool:
        if handle.cleanup_kind == "process" and handle.pid:
            try:
                proc = psutil.Process(handle.pid)
                return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                return False
            except psutil.AccessDenied:
                return True
        return True

    def _win_stop_process(pid: int, name: str) -> None:
        try:
            proc = psutil.Process(pid)
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except psutil.TimeoutExpired:
                proc.kill()
        except psutil.NoSuchProcess:
            pass
        except Exception:
            pass

    surya_spawn._server_is_alive = _win_server_is_alive
    surya_spawn._stop_process = _win_stop_process
    _SURYA_WIN_PATCHED = True


def _ensure_windows_llama_server() -> str:
    """Localiza llama-server.exe o descarga automáticamente el binario oficial en .venv/llama_cpp/."""
    configured = os.getenv("LLAMA_CPP_BINARY", "").strip()
    if configured and Path(configured).is_file():
        return str(Path(configured).resolve())

    venv_root = Path(sys.executable).resolve().parent.parent
    local_candidates = [
        venv_root / "llama_cpp" / "llama-server.exe",
        Path(".venv") / "llama_cpp" / "llama-server.exe",
    ]
    for candidate in local_candidates:
        if candidate.is_file():
            return str(candidate.resolve())

    in_path = shutil.which(configured or "llama-server")
    if in_path:
        return in_path

    if sys.platform != "win32":
        raise RuntimeError(
            "No se encontró 'llama-server' en PATH. Instala llama.cpp o usa '--marker-mode fast'."
        )

    flavor = "vulkan" if _has_vulkan_or_nvidia_gpu() else "cpu"
    dest_dir = venv_root / "llama_cpp"
    dest_dir.mkdir(parents=True, exist_ok=True)
    log(f"  [Marker] Descargando runtime oficial llama.cpp ({flavor} x64) en {dest_dir}...")

    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5"
    req = urllib.request.Request(api_url, headers={"User-Agent": "math-book-translator"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.loads(resp.read().decode("utf-8"))

    target_suffix = f"bin-win-{flavor}-x64.zip"
    asset = next(
        (
            a
            for rel in releases
            for a in rel.get("assets", [])
            if target_suffix in a.get("name", "")
        ),
        None,
    )
    if asset is None:
        raise RuntimeError(f"No se encontró el paquete '{target_suffix}' en ggml-org/llama.cpp.")

    dl_req = urllib.request.Request(asset["browser_download_url"], headers={"User-Agent": "math-book-translator"})
    with urllib.request.urlopen(dl_req, timeout=180) as dl_resp:
        raw_zip = dl_resp.read()
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        zf.extractall(dest_dir)

    found = next(dest_dir.rglob("llama-server.exe"), None)
    if found is None:
        raise RuntimeError(f"Se descargó {asset['name']}, pero no contiene llama-server.exe.")
    return str(found.resolve())


def create_marker_models(marker_mode: str) -> dict:
    """Inicializa y carga en memoria una sola vez los modelos locales de Marker."""
    try:
        from marker.models import create_model_dict
    except ImportError as exc:
        raise RuntimeError(
            "marker-pdf no está instalado en este entorno. Ejecuta: .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt"
        ) from exc

    _patch_surya_windows_process_lifecycle()

    needs_vlm = marker_mode in ("balanced", "accurate")
    if needs_vlm:
        llama_bin = _ensure_windows_llama_server() if sys.platform == "win32" else os.getenv("LLAMA_CPP_BINARY", "llama-server")
        os.environ["LLAMA_CPP_BINARY"] = llama_bin
        os.environ.setdefault("SURYA_INFERENCE_BACKEND", "llamacpp")
        os.environ.setdefault("SURYA_GGUF_MODEL_FILE", "surya-2.5-Q8_0.gguf")
        os.environ.setdefault("SURYA_INFERENCE_PARALLEL", "1")
        os.environ.setdefault("SURYA_INFERENCE_CTX_SIZE", "12288")
        # Evita errores de cómputo Vulkan del proyector visual en GPUs NVIDIA Pascal (ej. GTX 1050 Ti)
        if sys.platform == "win32":
            os.environ.setdefault("LLAMA_CPP_NO_MMPROJ_OFFLOAD", "true")

        # Sincronizar con surya.settings si el módulo ya fue importado
        from surya.settings import settings as surya_settings

        surya_settings.LLAMA_CPP_BINARY = os.environ["LLAMA_CPP_BINARY"]
        surya_settings.SURYA_INFERENCE_BACKEND = os.environ["SURYA_INFERENCE_BACKEND"]
        surya_settings.SURYA_GGUF_MODEL_FILE = os.environ["SURYA_GGUF_MODEL_FILE"]
        surya_settings.SURYA_INFERENCE_PARALLEL = int(os.environ["SURYA_INFERENCE_PARALLEL"])
        surya_settings.SURYA_INFERENCE_CTX_SIZE = int(os.environ["SURYA_INFERENCE_CTX_SIZE"])
        surya_settings.LLAMA_CPP_NO_MMPROJ_OFFLOAD = os.environ.get("LLAMA_CPP_NO_MMPROJ_OFFLOAD", "").lower() in (
            "1",
            "true",
            "yes",
        )

    load_indra = marker_mode != "accurate"
    no_server = not needs_vlm
    log(f"\n[MARKER] Inicializando modelos locales (modo={marker_mode})...")
    return create_model_dict(
        inference_backend="llamacpp" if needs_vlm else None,
        load_indra=load_indra,
        no_server=no_server,
    )


def shutdown_marker_models(marker_models: dict | None) -> None:
    """Detiene limpiamente el servidor de inferencia local de Surya si fue iniciado."""
    if not marker_models:
        return
    try:
        from marker.models import shutdown_models

        shutdown_models(marker_models)
    except Exception:
        pass


def _rewrite_and_save_marker_images(
    markdown_text: str,
    images: dict,
    output_dir: Path,
    chapter: str,
) -> str:
    """Guarda las figuras detectadas por Marker en output_dir/images/<cap>/ y ajusta enlaces."""
    if not images:
        return markdown_text

    img_dir = output_dir / "images" / chapter
    img_dir.mkdir(parents=True, exist_ok=True)
    for img_name, pil_img in images.items():
        target = img_dir / img_name
        pil_img.save(target)
        # Desde output_dir/en/<cap>.md la ruta relativa válida es ../images/<cap>/<img_name>
        safe_rel = f"../images/{chapter}/{img_name}"
        markdown_text = markdown_text.replace(f"]({img_name})", f"]({safe_rel})")
    return markdown_text


def _extract_meta_file(output_dir: Path, chapter: str) -> Path:
    return output_dir / ".cache" / chapter / "extract_meta.json"


def cached_page_range(output_dir: Path, chapter: str) -> str | None:
    """Rango de páginas de la transcripción guardada; None si es completa o no consta."""
    try:
        meta = json.loads(_extract_meta_file(output_dir, chapter).read_text(encoding="utf-8"))
        return meta.get("page_range")
    except (OSError, ValueError, AttributeError):
        return None


def resolve_page_range(pdf_path: Path, page_range: str | None, max_pages: int | None) -> str | None:
    """Traduce --page-range/--max-pages al rango efectivo; None significa capítulo completo."""
    if page_range is not None or max_pages is None:
        return page_range
    return f"0-{max_pages - 1}" if max_pages < get_pdf_page_count(pdf_path) else None


def can_reuse_extraction(output_dir: Path, chapter: str, wanted_range: str | None) -> bool:
    """Una transcripción completa sirve siempre; una parcial, solo para el mismo rango."""
    if read_nonempty_cache(output_dir / "en" / f"{chapter}.md") is None:
        return False
    cached_range = cached_page_range(output_dir, chapter)
    return cached_range is None or cached_range == wanted_range


def extract_chapter_with_marker(
    marker_models: dict,
    pdf_path: Path,
    output_dir: Path,
    marker_mode: str = "balanced",
    force_ocr: bool = False,
    extract_images: bool = False,
    page_range: str | None = None,
    max_pages: int | None = None,
    force: bool = False,
) -> Path:
    """Fase 1: Transcribe un capítulo PDF a Markdown + LaTeX en inglés usando Marker local."""
    from marker.config.parser import ConfigParser
    from marker.output import text_from_rendered

    chapter = pdf_path.stem
    en_dir = output_dir / "en"
    cache_dir = output_dir / ".cache" / chapter
    en_dir.mkdir(parents=True, exist_ok=True)
    en_out = en_dir / f"{chapter}.md"

    effective_range = resolve_page_range(pdf_path, page_range, max_pages)
    if not force:
        if can_reuse_extraction(output_dir, chapter, effective_range):
            log(f"\n[EXTRACCIÓN] {pdf_path.name}: usando transcripción existente en {en_out}")
            return en_out
        if en_out.exists() and cached_page_range(output_dir, chapter) is not None:
            log(f"\n[EXTRACCIÓN] {pdf_path.name}: la transcripción guardada es parcial; se vuelve a extraer.")

    # Limpiar posibles lotes legados en_batch_*.md para que Fase 2 use siempre en/<cap>.md
    if cache_dir.exists():
        for legacy_batch in cache_dir.glob("en_batch_*.md"):
            legacy_batch.unlink(missing_ok=True)

    total_pages = get_pdf_page_count(pdf_path)
    range_label = f"rango={effective_range} de {total_pages} págs" if effective_range else f"{total_pages} págs"
    log(
        f"\n[EXTRACCIÓN - MARKER] {pdf_path.name} ({range_label}, "
        f"modo={marker_mode}, force_ocr={force_ocr})"
    )

    t_start = time.perf_counter()
    internal_mode = "vllm" if marker_mode == "accurate" else marker_mode
    cli_opts: dict = {
        "output_format": "markdown",
        "mode": internal_mode,
        "force_ocr": force_ocr or (marker_mode == "accurate"),
        "disable_image_extraction": not extract_images,
    }
    if effective_range:
        cli_opts["page_range"] = effective_range

    config_parser = ConfigParser(cli_opts)
    converter_cls = config_parser.get_converter_cls()
    converter = converter_cls(
        config=config_parser.generate_config_dict(),
        artifact_dict=marker_models,
        processor_list=config_parser.get_processors(),
        renderer=config_parser.get_renderer(),
        llm_service=None,
    )

    rendered = converter(str(pdf_path))
    raw_md, _, images = text_from_rendered(rendered)
    if extract_images and images:
        raw_md = _rewrite_and_save_marker_images(raw_md, images, output_dir, chapter)
        log(f"  Figuras extraídas: {len(images)} en {output_dir / 'images' / chapter}")

    cleaned_md = normalize_markdown_latex(strip_outer_markdown_fence(raw_md)) + "\n"
    # Una interrupción entre ambas escrituras nunca debe dejar un texto parcial marcado como completo
    meta_file = _extract_meta_file(output_dir, chapter)
    meta_text = json.dumps({"page_range": effective_range}) + "\n"
    if effective_range is not None:
        atomic_write_text(meta_file, meta_text)
    atomic_write_text(en_out, cleaned_md)
    if effective_range is None:
        atomic_write_text(meta_file, meta_text)

    elapsed = time.perf_counter() - t_start
    issues = validate_markdown_latex(cleaned_md)
    if issues:
        log(f"  [AVISO LaTeX en EN {en_out.name}]: " + " | ".join(issues))
    log(f"  -> Guardado: {en_out} ({elapsed:.1f}s)")
    return en_out


# ---------------------------------------------------------------------------
# Cliente Gemini API, control de thinking y reintentos inteligentes (Fase 2)
# ---------------------------------------------------------------------------

def create_genai_client(api_key: str, timeout_ms: int = 120_000):
    """Inicializa el cliente google-genai con timeout HTTP explícito."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "google-genai no está instalado. Instala dependencias con: pip install -r requirements.txt"
        ) from exc
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))


class IncompleteResponseError(RuntimeError):
    """Gemini dejó de generar antes de terminar; repetir la misma petición no lo resuelve."""


def _ensure_complete_response(resp) -> None:
    """Rechaza texto parcial: solo STOP (o sin motivo informado) indica una respuesta completa."""
    for cand in (getattr(resp, "candidates", None) or [])[:1]:
        reason = getattr(cand, "finish_reason", None)
        name = str(getattr(reason, "name", reason) or "").upper()
        if name in ("", "STOP", "FINISH_REASON_UNSPECIFIED"):
            continue
        hint = " Reduce --max-chunk-chars y vuelve a ejecutar." if name == "MAX_TOKENS" else ""
        raise IncompleteResponseError(f"Gemini devolvió una traducción incompleta (finish_reason={name}).{hint}")


def extract_response_text(resp) -> str:
    """Extrae el texto completo de la respuesta o lanza un error detallado con finish_reason."""
    _ensure_complete_response(resp)
    text = getattr(resp, "text", None)
    if text and text.strip():
        return text

    details: list[str] = []
    prompt_feedback = getattr(resp, "prompt_feedback", None)
    if prompt_feedback:
        details.append(f"prompt_feedback={prompt_feedback}")

    candidates = getattr(resp, "candidates", None) or []
    for idx, cand in enumerate(candidates):
        finish_reason = getattr(cand, "finish_reason", None)
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        part_texts = [p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False)]
        if part_texts:
            return "".join(part_texts)
        details.append(f"candidate[{idx}].finish_reason={finish_reason}")

    detail_str = ", ".join(details) if details else "sin candidatos en la respuesta"
    raise RuntimeError(f"La API devolvió una respuesta vacía ({detail_str}).")


def generate_content_safe(
    client,
    model: str,
    contents,
    system_instruction: str,
    temperature: float,
    thinking_budget: int,
):
    """Llama a generate_content recordando en memoria qué modelos no aceptan thinking_config."""
    from google.genai import types

    kwargs = {
        "system_instruction": system_instruction,
        "temperature": temperature,
    }
    with _THINKING_LOCK:
        use_thinking = thinking_budget >= 0 and model not in _MODELS_WITHOUT_THINKING

    if use_thinking:
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    **kwargs,
                    thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
                ),
            )
        except Exception as exc:
            err_lower = str(exc).lower()
            if "400" in err_lower or "invalid_argument" in err_lower:
                with _THINKING_LOCK:
                    _MODELS_WITHOUT_THINKING.add(model)
            else:
                raise

    return client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(**kwargs),
    )


def parse_retry_delay_seconds(error_msg: str) -> float | None:
    """Extrae el tiempo sugerido de espera ('retry in 21.6s' o 'retryDelay: 21s') de errores 429."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", error_msg, flags=re.IGNORECASE)
    if not match:
        match = re.search(r"retrydelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", error_msg, flags=re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def call_with_retry(fn, description: str, max_retries: int = 5):
    """Ejecuta una llamada a la API respetando retryDelay en límites RPM y abortando en cuotas diarias."""
    delay = 4.0
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except IncompleteResponseError as exc:
            raise RuntimeError(f"Error en {description}: {exc}") from exc
        except Exception as exc:
            raw_msg = str(exc)
            msg = raw_msg.lower()
            suggested_wait = parse_retry_delay_seconds(raw_msg)

            daily_quota = (
                "generaterequestsperday" in msg
                or "requests per day" in msg
                or (suggested_wait is not None and suggested_wait > 300)
            )
            content_blocked = any(
                token in msg for token in ("404", "not_found", "recitation", "prohibited", "safety", "block_reason")
            )
            blocked = daily_quota or content_blocked

            retryable = not blocked and any(
                token in msg
                for token in (
                    "429",
                    "rate",
                    "quota",
                    "resource_exhausted",
                    "500",
                    "502",
                    "503",
                    "504",
                    "timeout",
                    "unavailable",
                    "connection",
                    "respuesta vacía",
                )
            )
            if attempt == max_retries or not retryable:
                raise RuntimeError(f"Error en {description} (intento {attempt}/{max_retries}): {exc}") from exc

            wait_s = max(delay, (suggested_wait + 1.5) if suggested_wait is not None else delay)
            wait_s = min(wait_s, 90.0)
            log(f"  [reintento {attempt}/{max_retries}] {description}: esperando {wait_s:.0f}s tras error transitorio...")
            time.sleep(wait_s)
            delay = min(delay * 2, 60.0)


# ---------------------------------------------------------------------------
# Fase 2, 3 y 4: Traducción, Unión, Reparación y Validación PDF
# ---------------------------------------------------------------------------

def _sync_translation_cache(cache_dir: Path, source_hash: str, num_chunks: int, force: bool) -> None:
    """Invalida lotes es_batch_*.md si se usó --force o si cambió el archivo en/<cap>.md."""
    meta_file = cache_dir / "translate_meta.json"
    invalidate = force
    if not invalidate and meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if meta.get("en_sha256") != source_hash or meta.get("num_chunks") != num_chunks:
                invalidate = True
                log("  [INFO] El Markdown en inglés cambió; regenerando caché de traducción del capítulo.")
        except (OSError, ValueError, json.JSONDecodeError):
            invalidate = True

    if invalidate:
        for old_cache in cache_dir.glob("es_batch_*.md"):
            old_cache.unlink(missing_ok=True)

    atomic_write_text(
        meta_file,
        json.dumps({"en_sha256": source_hash, "num_chunks": num_chunks}, indent=2) + "\n",
    )


def translate_chapter(
    client,
    chapter: str,
    output_dir: Path,
    model: str,
    glossary_text: str,
    workers: int = 2,
    thinking_budget: int = 0,
    max_chunk_chars: int = 9000,
    force: bool = False,
) -> Path:
    """Fase 2: Traduce un capítulo de inglés a español aplicando glosario y validación LaTeX."""
    cache_dir = output_dir / ".cache" / chapter
    en_file = output_dir / "en" / f"{chapter}.md"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if en_file.exists() and en_file.read_text(encoding="utf-8").strip():
        en_full_text = en_file.read_text(encoding="utf-8")
        chunks = split_markdown_into_chunks(en_full_text, max_chars=max_chunk_chars)
        sources = [(f"{idx + 1:03d}", chunk) for idx, chunk in enumerate(chunks)]
        _sync_translation_cache(cache_dir, sha256_text(en_full_text), len(sources), force=force)
    else:
        batch_en_files = sorted(cache_dir.glob("en_batch_*.md"))
        if batch_en_files:
            if force:
                for old_cache in cache_dir.glob("es_batch_*.md"):
                    old_cache.unlink(missing_ok=True)
            sources = [
                (f.stem.replace("en_batch_", ""), f.read_text(encoding="utf-8"))
                for f in batch_en_files
                if f.read_text(encoding="utf-8").strip()
            ]
        else:
            raise FileNotFoundError(
                f"No se encontró '{en_file}'. Ejecuta primero '--step extract' con Marker."
            )

    partial_range = cached_page_range(output_dir, chapter)
    if partial_range is not None:
        log(f"\n[AVISO] {chapter}: la transcripción solo cubre las páginas {partial_range} (0-indexadas).")

    system_prompt = TRANSLATE_SYSTEM_PROMPT_TEMPLATE.format(glossary_lines=glossary_text)
    log(f"\n[TRADUCCIÓN] {chapter} ({len(sources)} fragmentos, hilos={workers}, modelo={model})")

    results: dict[int, str] = {}
    pending: list[tuple[int, str, str, Path]] = []
    for idx, (batch_tag, en_text) in enumerate(sources):
        cache_es = cache_dir / f"es_batch_{batch_tag}.md"
        cached_es = None if force else read_nonempty_cache(cache_es)
        if cached_es is not None:
            log(f"  Fragmento {batch_tag}/{len(sources)}: usando caché")
            results[idx] = cached_es
        else:
            pending.append((idx, batch_tag, en_text, cache_es))

    def _process_translate_batch(item: tuple[int, str, str, Path]) -> tuple[int, str]:
        idx, batch_tag, en_text, cache_es = item
        log(f"  Fragmento {batch_tag}/{len(sources)}: traduciendo al español...")
        prompt = (
            "Traduce el siguiente fragmento Markdown + LaTeX del inglés al español, "
            "respetando estrictamente todas las fórmulas, matrices, tablas y la sintaxis Markdown:\n\n"
            f"{en_text}"
        )

        def _call():
            resp = generate_content_safe(
                client=client,
                model=model,
                contents=prompt,
                system_instruction=system_prompt,
                temperature=0.1,
                thinking_budget=thinking_budget,
            )
            return extract_response_text(resp)

        raw_es = call_with_retry(_call, f"traducción {chapter} fragmento {batch_tag}")
        es_md = normalize_markdown_latex(strip_outer_markdown_fence(raw_es))
        es_md = strip_translator_notes(es_md, en_text)
        atomic_write_text(cache_es, es_md)

        issues = validate_markdown_latex(es_md)
        warnings = compare_translation(en_text, es_md)
        for msg in issues:
            log(f"    [ERROR LaTeX fragmento {batch_tag}]: {msg}")
        for msg in warnings:
            log(f"    [AVISO comparación fragmento {batch_tag}]: {msg}")
        if not issues and not warnings:
            log(f"  Fragmento {batch_tag}/{len(sources)} traducido.")
        return idx, es_md

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(pending)))) as pool:
            futures = [pool.submit(_process_translate_batch, item) for item in pending]
            for fut in as_completed(futures):
                idx, es_md = fut.result()
                results[idx] = es_md

    es_batches = [results[i] for i in range(len(sources))]
    es_out = output_dir / f"{chapter}_es.md"
    full_es = "\n\n".join(es_batches).strip() + "\n"
    # En output_dir/<cap>_es.md las figuras están en images/<cap>/ (sin ../)
    full_es = full_es.replace(f"](../images/{chapter}/", f"](images/{chapter}/")
    atomic_write_text(es_out, full_es)
    log(f"  -> Guardado: {es_out}")

    total_issues = validate_markdown_latex(full_es)
    total_issues += compare_translation("\n\n".join(text for _, text in sources), full_es)
    if total_issues:
        log(f"  [REVISAR {es_out.name}]: " + " | ".join(total_issues))
    else:
        log(f"  [OK] Validación superada para {es_out.name}")
    return es_out


def merge_chapters(es_files: list[Path], output_dir: Path) -> Path:
    """Fase 4: Une todos los capítulos *_es.md en orden numérico natural dentro de libro_completo_es.md."""
    merged_path = output_dir / "libro_completo_es.md"
    parts: list[str] = []
    for path in sorted(es_files, key=natural_key):
        if path.exists():
            parts.append(path.read_text(encoding="utf-8").strip())
    atomic_write_text(merged_path, "\n\n---\n\n".join(parts) + "\n")
    log(f"\n[UNIÓN] Libro completo generado en: {merged_path}")
    return merged_path


def run_dry_run(
    pdfs: list[Path],
    output_dir: Path,
    marker_mode: str,
    translate_model: str,
    workers: int,
    max_chunk_chars: int,
) -> None:
    """Muestra resumen de capítulos, transcripciones Marker y estado de caché sin iniciar modelos ni API."""
    log("=== MODO DRY-RUN (sin ejecutar Marker ni llamadas a Gemini API) ===")
    log(f"Extracción local: Marker (modo={marker_mode}) | Traducción: {translate_model} (hilos={workers})")
    total_pages = 0
    for pdf in pdfs:
        pages = get_pdf_page_count(pdf)
        total_pages += pages
        chapter = pdf.stem
        en_file = output_dir / "en" / f"{chapter}.md"
        es_file = output_dir / f"{chapter}_es.md"
        cache_dir = output_dir / ".cache" / chapter

        en_text = read_nonempty_cache(en_file)
        if en_text is not None:
            chunks = split_markdown_into_chunks(en_text, max_chars=max_chunk_chars)
            en_status = f"listo ({len(chunks):2d} frags)"
            es_cached = (
                sum(1 for i in range(len(chunks)) if read_nonempty_cache(cache_dir / f"es_batch_{i + 1:03d}.md"))
                if cache_dir.exists()
                else 0
            )
            es_cache_str = f"{es_cached:2d}/{len(chunks):2d}"
        else:
            en_status = "pendiente       "
            es_cached = len([f for f in cache_dir.glob("es_batch_*.md") if read_nonempty_cache(f)]) if cache_dir.exists() else 0
            es_cache_str = f"{es_cached:2d}/? "

        final_str = "listo" if read_nonempty_cache(es_file) else "pendiente"
        log(
            f"  - {pdf.name:14s} | {pages:3d} págs | EN: {en_status} "
            f"| caché ES: {es_cache_str} | final ES: {final_str}"
        )
    log(f"Total: {len(pdfs)} capítulos, {total_pages} páginas.")
    log(f"Carpeta de salida: {output_dir.resolve()}")


def find_pandoc_and_tex_env() -> tuple[str | None, dict[str, str]]:
    """Localiza pandoc (PATH o RStudio) y agrega TinyTeX al PATH si existe."""
    env = os.environ.copy()
    tinytex_bin = Path(os.environ.get("APPDATA", "")) / "TinyTeX" / "bin" / "windows"
    if tinytex_bin.exists():
        env["PATH"] = f"{tinytex_bin}{os.pathsep}{env.get('PATH', '')}"

    pandoc = shutil.which("pandoc", path=env.get("PATH"))
    if not pandoc:
        rstudio_pandoc = Path(r"C:\Program Files\RStudio\resources\app\bin\quarto\bin\tools\pandoc.exe")
        if rstudio_pandoc.exists():
            pandoc = str(rstudio_pandoc)
    return pandoc, env


FORMAL_LATEX_HEADER = r"""\usepackage{booktabs}
\usepackage{array}
\usepackage{float}
\renewcommand{\arraystretch}{1.25}
\setlength{\tabcolsep}{8pt}
\setlength{\LTpre}{12pt}
\setlength{\LTpost}{12pt}
"""


def check_pdf_compilation(output_dir: Path, export_pdf: bool = False) -> int:
    """Compila Markdown -> LaTeX -> PDF con Pandoc + xelatex/pdflatex (Times New Roman y tablas formales)."""
    pandoc, env = find_pandoc_and_tex_env()
    if not pandoc:
        log("Error: no se encontró 'pandoc' en PATH ni en RStudio.", err=True)
        return 1

    es_files = sorted(output_dir.glob("*_es.md"), key=natural_key)
    es_files = [f for f in es_files if f.name != "libro_completo_es.md"]
    targets = es_files
    if not targets and (output_dir / "en").exists():
        targets = sorted((output_dir / "en").glob("*.md"), key=natural_key)
    if not targets:
        log(f"No hay archivos Markdown para compilar en {output_dir}.")
        return 0

    use_xelatex = bool(shutil.which("xelatex", path=env.get("PATH")))
    engine = "xelatex" if use_xelatex else "pdflatex"
    mode_label = "EXPORTACIÓN PDF FORMAL" if export_pdf else "VALIDACIÓN DE COMPILACIÓN PDF"
    log(f"=== {mode_label} (Pandoc + {engine} | Times New Roman + booktabs) ===")
    exit_code = 0
    resource_path = os.pathsep.join(
        [str(output_dir.resolve()), str((output_dir / "en").resolve()), str((output_dir / "images").resolve())]
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        header_file = Path(tmpdir) / "formal_header.tex"
        header_content = FORMAL_LATEX_HEADER
        if not use_xelatex:
            header_content = "\\renewcommand{\\rmdefault}{ptm}\n" + header_content
        header_file.write_text(header_content, encoding="utf-8")
        for md_file in targets:
            pdf_out = (md_file.with_suffix(".pdf")) if export_pdf else (Path(tmpdir) / f"{md_file.stem}.pdf")
            cmd = [
                pandoc,
                str(md_file),
                "--from",
                "markdown+autolink_bare_uris+tex_math_single_backslash",
                "--resource-path",
                resource_path,
                "--pdf-engine",
                engine,
                "--include-in-header",
                str(header_file),
                "--variable",
                "geometry:margin=1in",
                "--variable",
                "fontsize=11pt",
            ]
            if use_xelatex:
                cmd.extend(["--variable", "mainfont=Times New Roman"])
            cmd.extend(["-o", str(pdf_out)])
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode == 0 and pdf_out.exists():
                log(f"  [PDF OK]   {pdf_out.name} ({pdf_out.stat().st_size:,} bytes)")
            else:
                exit_code = 1
                log(f"  [PDF FAIL] {md_file.name}")
                err_lines = [ln for ln in (proc.stderr or proc.stdout).splitlines() if ln.strip()]
                for ln in err_lines[-8:]:
                    log(f"    {ln}")
    return exit_code


def run_repair_and_validate(output_dir: Path, repair: bool = False) -> int:
    """Valida (y opcionalmente repara con --repair) los archivos Markdown existentes."""
    if repair and output_dir.exists():
        log("=== NORMALIZACIÓN / REPARACIÓN DE ARCHIVOS EXISTENTES ===")
        targets = (
            list(output_dir.glob("*_es.md"))
            + list((output_dir / "en").glob("*.md"))
            + list((output_dir / ".cache").glob("*/*.md"))
        )
        fixed_count = 0
        for path in targets:
            if not path.is_file():
                continue
            original = path.read_text(encoding="utf-8")
            cleaned = normalize_markdown_latex(original)
            if path.suffix == ".md" and path.parent.parent != (output_dir / ".cache"):
                cleaned += "\n"
            if cleaned != original:
                atomic_write_text(path, cleaned)
                fixed_count += 1
                log(f"  [REPARADO] {path.relative_to(output_dir)}")
        log(f"Archivos actualizados: {fixed_count}\n")

    log("=== VALIDACIÓN DE ARCHIVOS MARKDOWN + LATEX ===")
    es_files = sorted(output_dir.glob("*_es.md"), key=natural_key)
    es_files = [f for f in es_files if f.name != "libro_completo_es.md"]
    en_files = sorted((output_dir / "en").glob("*.md"), key=natural_key) if (output_dir / "en").exists() else []

    if not es_files and not en_files:
        log(f"No hay archivos Markdown para validar en {output_dir}.")
        return 0

    exit_code = 0
    if not es_files:
        for en_file in en_files:
            issues = validate_markdown_latex(en_file.read_text(encoding="utf-8"))
            if not issues:
                log(f"  [OK EN] {en_file.name}")
            else:
                exit_code = 1
                log(f"  [REVISAR EN] {en_file.name}")
                for msg in issues:
                    log(f"    - ERROR: {msg}")
        return exit_code

    for es_file in es_files:
        chapter = es_file.stem.removesuffix("_es")
        es_text = es_file.read_text(encoding="utf-8")
        issues = validate_markdown_latex(es_text)
        en_file = output_dir / "en" / f"{chapter}.md"
        warnings = compare_translation(en_file.read_text(encoding="utf-8"), es_text) if en_file.exists() else []
        if not issues and not warnings:
            log(f"  [OK] {es_file.name}")
        else:
            if issues:
                exit_code = 1
            log(f"  [REVISAR] {es_file.name}")
            for msg in issues:
                log(f"    - ERROR: {msg}")
            for msg in warnings:
                log(f"    - AVISO: {msg}")
    return exit_code


# ---------------------------------------------------------------------------
# Interfaz de línea de comandos (CLI)
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convierte capítulos PDF matemáticos a Markdown + LaTeX con Marker local y los traduce con Gemini API."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("Capitulos Originales"))
    parser.add_argument("--output-dir", type=Path, default=Path("Capitulos Traducidos"))
    parser.add_argument("--glossary", type=Path, default=Path("glosario.json"))
    parser.add_argument("--chapters", nargs="*", help="Nombres de capítulos sin .pdf (ej: cap1 cap2)")
    parser.add_argument("--step", choices=["all", "extract", "translate"], default="all")
    parser.add_argument(
        "--marker-mode",
        choices=list(MARKER_MODES),
        default=None,
        help="Modo de Marker: balanced (recomendado para matrices), fast (solo ONNX rápido), accurate (VLM total), no_ocr",
    )
    parser.add_argument("--force-ocr", action="store_true", help="Fuerza OCR visual completo en todas las páginas")
    parser.add_argument("--extract-images", action="store_true", help="Guarda figuras/gráficos en output_dir/images/<cap>/ (activo por defecto)")
    parser.add_argument("--no-images", action="store_true", help="Desactiva la extracción de figuras/gráficos del PDF")
    parser.add_argument("--page-range", type=str, default=None, help="Rango de páginas 0-indexado para Marker (ej: '0-5' o '0,2-4')")
    parser.add_argument("--max-pages", type=int, default=None, help="Limita a las primeras N páginas por capítulo")
    parser.add_argument("--translate-model", type=str, default=None, help="Sobrescribe GEMINI_MODEL_TRANSLATE")
    parser.add_argument("--max-chunk-chars", type=int, default=None, help="Tamaño máximo en caracteres por fragmento a traducir")
    parser.add_argument("--workers", type=int, default=None, help="Fragmentos de traducción en paralelo (por defecto: 2)")
    parser.add_argument("--thinking-budget", type=int, default=None, help="Tokens de thinking en Gemini (0 = desactivado)")
    parser.add_argument("--merge", action="store_true", help="Une todos los *_es.md en libro_completo_es.md")
    parser.add_argument("--force", action="store_true", help="Ignora la caché del paso seleccionado y reprocesa")
    parser.add_argument("--dry-run", action="store_true", help="Muestra capítulos, páginas y caché sin ejecutar modelos")
    parser.add_argument("--validate-only", action="store_true", help="Valida LaTeX y Unicode en los Markdown existentes")
    parser.add_argument("--repair", action="store_true", help="Limpia artefactos (\\hfill, Unicode, matrices anchas, tablas) y valida")
    parser.add_argument("--check-pdf", action="store_true", help="Valida compilación real a PDF con Pandoc + pdflatex")
    parser.add_argument("--export-pdf", action="store_true", help="Exporta PDF formal (Times New Roman + tablas centradas) junto a los .md")
    return parser.parse_args()


def main() -> int:
    t0 = time.perf_counter()
    if load_dotenv is not None:
        load_dotenv(override=True)

    args = parse_args()
    marker_mode = (args.marker_mode or os.getenv("MARKER_MODE", "balanced")).strip().lower()
    if marker_mode not in MARKER_MODES:
        log(f"Error: MARKER_MODE inválido '{marker_mode}'. Opciones: {', '.join(MARKER_MODES)}.", err=True)
        return 1

    force_ocr = args.force_ocr or os.getenv("MARKER_FORCE_OCR", "").strip().lower() in ("1", "true", "yes")
    env_extract_images = os.getenv("MARKER_EXTRACT_IMAGES", "true").strip().lower() in ("1", "true", "yes")
    extract_images = False if args.no_images else (args.extract_images or env_extract_images)
    workers = args.workers or int(os.getenv("API_WORKERS", "2"))
    max_chunk_chars = args.max_chunk_chars or int(os.getenv("TRANSLATE_CHUNK_CHARS", "9000"))
    timeout_ms = int(os.getenv("GEMINI_TIMEOUT_MS", "120000"))
    thinking_budget = (
        args.thinking_budget if args.thinking_budget is not None else int(os.getenv("GEMINI_THINKING_BUDGET", "0"))
    )
    translate_model = args.translate_model or os.getenv("GEMINI_MODEL_TRANSLATE", "gemini-3.5-flash-lite")

    if workers < 1 or max_chunk_chars < 1000:
        log("Error: --workers >= 1 y --max-chunk-chars >= 1000 son obligatorios.", err=True)
        return 1
    if args.max_pages is not None and args.max_pages < 1:
        log("Error: --max-pages debe ser >= 1.", err=True)
        return 1

    if args.validate_only or args.repair:
        rc = run_repair_and_validate(args.output_dir, repair=args.repair)
        if (args.check_pdf or args.export_pdf) and rc == 0:
            return check_pdf_compilation(args.output_dir, export_pdf=args.export_pdf)
        return rc

    if args.check_pdf or args.export_pdf:
        return check_pdf_compilation(args.output_dir, export_pdf=args.export_pdf)

    if not args.input_dir.exists():
        log(f"Error: no existe la carpeta de entrada '{args.input_dir}'.", err=True)
        return 1

    all_pdfs = sorted(args.input_dir.glob("*.pdf"), key=natural_key)
    if args.chapters:
        wanted = {c.removesuffix(".pdf").lower() for c in args.chapters}
        pdfs = [p for p in all_pdfs if p.stem.lower() in wanted]
    else:
        pdfs = all_pdfs

    if not pdfs:
        log("No se encontraron capítulos PDF que coincidan con los criterios.", err=True)
        return 1

    if args.dry_run:
        run_dry_run(pdfs, args.output_dir, marker_mode, translate_model, workers, max_chunk_chars)
        return 0

    needs_translate = args.step in ("all", "translate")
    client = None
    glossary_text = ""
    if needs_translate:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "TU_CLAVE_AQUI":
            log(
                "Error: falta configurar GEMINI_API_KEY para el paso de traducción.\n"
                "Copia '.env.example' a '.env' y coloca tu clave real de Gemini API "
                "(o ejecuta '--step extract' para transcribir localmente con Marker sin API).",
                err=True,
            )
            return 1
        client = create_genai_client(api_key, timeout_ms=timeout_ms)
        glossary_text = load_glossary(args.glossary)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Fase 1: Extracción local con Marker (carga los modelos solo si algún capítulo necesita extracción)
    if args.step in ("all", "extract"):
        chapters_needing_marker = [
            pdf
            for pdf in pdfs
            if args.force
            or not can_reuse_extraction(
                args.output_dir, pdf.stem, resolve_page_range(pdf, args.page_range, args.max_pages)
            )
        ]
        marker_models = create_marker_models(marker_mode) if chapters_needing_marker else None
        try:
            for pdf in pdfs:
                extract_chapter_with_marker(
                    marker_models=marker_models or {},
                    pdf_path=pdf,
                    output_dir=args.output_dir,
                    marker_mode=marker_mode,
                    force_ocr=force_ocr,
                    extract_images=extract_images,
                    page_range=args.page_range,
                    max_pages=args.max_pages,
                    force=args.force,
                )
        finally:
            shutdown_marker_models(marker_models)

    # Fase 2: Traducción paralela con Gemini API + glosario
    if needs_translate:
        for pdf in pdfs:
            translate_chapter(
                client=client,
                chapter=pdf.stem,
                output_dir=args.output_dir,
                model=translate_model,
                glossary_text=glossary_text,
                workers=workers,
                thinking_budget=thinking_budget,
                max_chunk_chars=max_chunk_chars,
                force=args.force,
            )

    if args.merge:
        all_es = [
            f for f in sorted(args.output_dir.glob("*_es.md"), key=natural_key) if f.name != "libro_completo_es.md"
        ]
        merge_chapters(all_es, args.output_dir)

    elapsed = time.perf_counter() - t0
    log(f"\nProceso completado en {elapsed:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
