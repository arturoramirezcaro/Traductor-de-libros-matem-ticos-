#!/usr/bin/env python3
"""Pipeline de conversión y traducción de capítulos PDF de Modelos Lineales a Markdown + LaTeX.

Fases principales:
  1. extract:   PDF -> imágenes PNG (PyMuPDF) -> Markdown + LaTeX en inglés (Gemini multimodal)
  2. translate: Markdown en inglés -> Markdown en español con glosario técnico (Gemini)
  3. validate:  Verifica balance de delimitadores ($ / $$ / \\begin..\\end), conteo EN vs ES y Unicode
  4. merge:     (opcional) Une todos los capítulos traducidos en libro_completo_es.md
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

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
# Prompts del sistema
# ---------------------------------------------------------------------------

EXTRACT_SYSTEM_PROMPT = """Eres un transcriptor experto de libros académicos de estadística matemática y modelos lineales.
Tu tarea es transcribir con máxima fidelidad las páginas adjuntas de un PDF en inglés a formato Markdown limpio con matemáticas en LaTeX.

Reglas estrictas:
1. Transcribe TODO el contenido en orden de lectura natural (encabezados, párrafos, teoremas, demostraciones, ejemplos, ejercicios, notas al pie y tablas).
2. Usa encabezados Markdown coherentes (# para título de capítulo, ## para secciones, ### para subsecciones).
3. Escribe TODAS las fórmulas matemáticas en LaTeX válido:
   - Matemáticas en línea: $...$
   - Ecuaciones en bloque (display): $$...$$ en sus propias líneas.
   - Matrices y vectores: usa entornos LaTeX estándar como \\begin{bmatrix}...\\end{bmatrix}, \\begin{pmatrix}...\\end{pmatrix}, \\begin{vmatrix}...\\end{vmatrix} o \\begin{array}...\\end{array}.
   - Sistemas de ecuaciones y derivaciones multilínea: usa \\begin{aligned}...\\end{aligned} dentro de $$...$$.
   - Conserva exactamente los símbolos, negritas (\\mathbf{...} o \\boldsymbol{...}), tildes, sombreros (\\hat{...}), subíndices, superíndices y numeración de ecuaciones (por ejemplo \\tag{1.2} si aparece).
   - Para símbolos de fin de demostración o ejemplo (como □ o ■), usa simplemente `$\\square$` o `$\\blacksquare$` (NO uses `\\hfill`, ya que KaTeX/MathJax en Markdown no lo soporta).
4. Convierte las tablas a tablas Markdown válidas (| col1 | col2 | ...). Si una tabla contiene fórmulas muy complejas o celdas combinadas que Markdown no soporta, usa una tabla LaTeX o HTML limpia y legible.
5. Si hay una figura o gráfico, descríbelo brevemente en una línea con formato: `> [Figura X.Y: breve descripción fiel de lo que muestra]`.
6. Omite encabezados y pies de página repetitivos (número de página aislado, título corriente del capítulo).
7. Une palabras cortadas por guion al final de línea y evita saltos de línea artificiales dentro de un mismo párrafo.
8. NO traduzcas todavía: transcribe en el idioma original (inglés) usando únicamente alfabeto latino y comandos LaTeX estándar.
9. NO envuelvas toda tu respuesta en un bloque ```markdown ... ```. Devuelve directamente el Markdown.
10. NO inventes, omitas ni resumas contenido. Si un símbolo es ilegible, marca `[?]`.
"""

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
TRANSLATOR_NOTE_RE = re.compile(
    r"\s*\*?\((?:Nota(?:\s+del\s+traductor)?|Translator'?s?\s+note)\s*:[^)\n]*\)\*?",
    flags=re.IGNORECASE,
)

_PRINT_LOCK = threading.Lock()
_THINKING_LOCK = threading.Lock()
_MODELS_WITHOUT_THINKING: set[str] = set()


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


def load_glossary(glossary_path: Path) -> str:
    """Carga glosario.json y lo formatea como lista Markdown para el prompt de traducción."""
    if not glossary_path.exists():
        return "- (Sin glosario configurado)"
    with glossary_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return "\n".join(f"- {en} -> {es}" for en, es in data.items())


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
        # Si hay múltiples etiquetas en un mismo bloque, convertirlas a texto alineado para evitar error de amsmath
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


def normalize_markdown_latex(text: str) -> str:
    """Limpia artefactos comunes de LLM y comandos LaTeX incompatibles con KaTeX/MathJax/pdflatex."""
    # 1. \hfill no es soportado en KaTeX/MathJax dentro de $...$
    text = re.sub(r"\\hfill\s*", "", text)
    # 2. Eliminar posibles notas meta insertadas por el modelo (ej. *(Nota: conservar la fórmula exacta)*)
    text = TRANSLATOR_NOTE_RE.sub("", text)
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
    # 6. Normalizar $$$ -> $$ y evitar que ---/----- seguido de texto dispare multiline_tables en Pandoc
    text = re.sub(r"(?<!\\)\${3,}", "$$", text)
    text = re.sub(r"(\n\s*\n\s*-{3,}\s*)\n([^\s\n])", r"\1\n\n\2", text)
    # 7. Normalizar saltos de línea excesivos (máximo 2 líneas en blanco seguidas)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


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


def compare_math_counts(en_text: str, es_text: str) -> list[str]:
    """Compara cantidad de bloques $$ y entornos \\begin{...} entre inglés y español."""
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
    """Divide un Markdown externo en bloques por encabezados/párrafos sin romper ecuaciones."""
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
# Manejo de PDF y metadatos de caché por capítulo
# ---------------------------------------------------------------------------

def get_pdf_page_count(pdf_path: Path) -> int:
    """Devuelve el número total de páginas de un PDF usando PyMuPDF."""
    if pymupdf is None:
        raise RuntimeError(
            "PyMuPDF no está instalado. Instala dependencias con: pip install -r requirements.txt"
        )
    with pymupdf.open(pdf_path) as doc:
        return len(doc)


def render_pdf_batch_png(pdf_path: Path, start_page: int, end_page: int, dpi: int) -> list[bytes]:
    """Renderiza el rango de páginas [start_page, end_page) (0-indexado) como PNG en memoria."""
    images: list[bytes] = []
    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)
    with pymupdf.open(pdf_path) as doc:
        for page_idx in range(start_page, end_page):
            page = doc[page_idx]
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            images.append(pix.tobytes("png"))
    return images


def resolve_chapter_batch_size(
    cache_dir: Path,
    target_pages: int,
    requested_ppb: int,
    force: bool = False,
) -> tuple[int, bool]:
    """Determina el pages_per_batch efectivo para un capítulo protegiendo cachés previas.

    Devuelve (effective_pages_per_batch, reused_from_existing_cache).
    """
    meta_file = cache_dir / "meta.json"
    if force or not cache_dir.exists():
        return requested_ppb, False

    existing_en = sorted(cache_dir.glob("en_batch_*.md"))
    if not existing_en:
        return requested_ppb, False

    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            cached_ppb = int(meta.get("pages_per_batch", requested_ppb))
            if cached_ppb > 0 and cached_ppb != requested_ppb:
                return cached_ppb, True
            return requested_ppb, False
        except (ValueError, OSError, json.JSONDecodeError):
            pass

    # Inferencia compatible con cachés antiguas sin meta.json (ej. cap1 con 11 lotes para 42 págs -> 4)
    highest_idx = max(int(re.search(r"(\d+)$", f.stem).group(1)) for f in existing_en if re.search(r"(\d+)$", f.stem))
    expected_with_requested = math.ceil(target_pages / requested_ppb)
    if highest_idx != expected_with_requested and len(existing_en) == highest_idx:
        for candidate_ppb in range(1, target_pages + 1):
            if math.ceil(target_pages / candidate_ppb) == highest_idx:
                return candidate_ppb, True

    return requested_ppb, False


def save_chapter_cache_meta(cache_dir: Path, pages_per_batch: int, dpi: int, target_pages: int) -> None:
    """Guarda metadatos del particionado en .cache/<cap>/meta.json."""
    meta_file = cache_dir / "meta.json"
    payload = {
        "pages_per_batch": pages_per_batch,
        "dpi": dpi,
        "target_pages": target_pages,
    }
    atomic_write_text(meta_file, json.dumps(payload, indent=2) + "\n")


# ---------------------------------------------------------------------------
# Cliente Gemini API, control de thinking y reintentos inteligentes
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


def extract_response_text(resp) -> str:
    """Extrae el texto útil de la respuesta o lanza un error detallado con finish_reason."""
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
        except Exception as exc:
            raw_msg = str(exc)
            msg = raw_msg.lower()
            suggested_wait = parse_retry_delay_seconds(raw_msg)

            # Si el servidor pide esperar más de 5 minutos o reporta cuota diaria, no tiene sentido reintentar ahora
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
# Fases principales del flujo: Extracción, Traducción, Unión, Reparación
# ---------------------------------------------------------------------------

def extract_chapter(
    client,
    pdf_path: Path,
    output_dir: Path,
    model: str,
    pages_per_batch: int,
    dpi: int,
    workers: int = 2,
    thinking_budget: int = 0,
    force: bool = False,
    max_pages: int | None = None,
) -> Path:
    """Fase 1: Extrae un capítulo PDF por lotes de páginas PNG a Markdown + LaTeX en inglés."""
    from google.genai import types

    chapter = pdf_path.stem
    cache_dir = output_dir / ".cache" / chapter
    en_dir = output_dir / "en"
    cache_dir.mkdir(parents=True, exist_ok=True)
    en_dir.mkdir(parents=True, exist_ok=True)

    total_pages = get_pdf_page_count(pdf_path)
    target_pages = min(total_pages, max_pages) if max_pages else total_pages

    if force:
        for old_cache in cache_dir.glob("en_batch_*.md"):
            old_cache.unlink(missing_ok=True)

    effective_ppb, reused_ppb = resolve_chapter_batch_size(cache_dir, target_pages, pages_per_batch, force=force)
    if reused_ppb:
        log(
            f"  [INFO] {chapter}: conservando pages_per_batch={effective_ppb} de la caché existente "
            f"(usa --force si deseas rehacerlo con {pages_per_batch})."
        )
    num_batches = math.ceil(target_pages / effective_ppb)
    save_chapter_cache_meta(cache_dir, effective_ppb, dpi, target_pages)

    log(
        f"\n[EXTRACCIÓN] {pdf_path.name} ({target_pages}/{total_pages} págs, "
        f"{num_batches} lotes de {effective_ppb} págs, hilos={workers}, modelo={model})"
    )

    results: dict[int, str] = {}
    pending: list[tuple[int, int, int, Path]] = []
    for batch_idx in range(num_batches):
        start_p = batch_idx * effective_ppb
        end_p = min(start_p + effective_ppb, target_pages)
        cache_file = cache_dir / f"en_batch_{batch_idx + 1:03d}.md"
        cached_text = None if force else read_nonempty_cache(cache_file)
        if cached_text is not None:
            log(f"  Lote {batch_idx + 1}/{num_batches} (págs {start_p + 1}-{end_p}): usando caché")
            results[batch_idx] = cached_text
        else:
            pending.append((batch_idx, start_p, end_p, cache_file))

    def _extract_range(s_p: int, e_p: int, label: str) -> str:
        png_pages = render_pdf_batch_png(pdf_path, s_p, e_p, dpi=dpi)
        contents: list = [
            f"Transcribe fielmente las siguientes {len(png_pages)} páginas "
            f"(páginas {s_p + 1} a {e_p} del archivo {pdf_path.name}) a Markdown con fórmulas en LaTeX. "
            "No agregues texto introductorio."
        ]
        for png_bytes in png_pages:
            contents.append(types.Part.from_bytes(data=png_bytes, mime_type="image/png"))

        def _call():
            resp = generate_content_safe(
                client=client,
                model=model,
                contents=contents,
                system_instruction=EXTRACT_SYSTEM_PROMPT,
                temperature=0.0,
                thinking_budget=thinking_budget,
            )
            return extract_response_text(resp)

        raw_md = call_with_retry(_call, label)
        return normalize_markdown_latex(strip_outer_markdown_fence(raw_md))

    def _fallback_single_page_text(p_idx: int) -> str:
        try:
            import pymupdf4llm  # type: ignore

            return normalize_markdown_latex(pymupdf4llm.to_markdown(str(pdf_path), pages=[p_idx]))
        except Exception:
            with pymupdf.open(pdf_path) as doc:
                return normalize_markdown_latex(doc[p_idx].get_text("text"))

    def _process_extract_batch(item: tuple[int, int, int, Path]) -> tuple[int, str]:
        batch_idx, start_p, end_p, cache_file = item
        log(f"  Lote {batch_idx + 1}/{num_batches} (págs {start_p + 1}-{end_p}): renderizando y transcribiendo...")
        try:
            md = _extract_range(start_p, end_p, f"extracción {chapter} lote {batch_idx + 1}")
        except RuntimeError as exc:
            if "recitation" not in str(exc).lower():
                raise
            log(f"  [AVISO RECITATION] {chapter} lote {batch_idx + 1}: reintentando página por página...")
            page_mds: list[str] = []
            for p_idx in range(start_p, end_p):
                try:
                    page_mds.append(_extract_range(p_idx, p_idx + 1, f"extracción {chapter} pág {p_idx + 1}"))
                except RuntimeError as page_exc:
                    if "recitation" not in str(page_exc).lower():
                        raise
                    log(f"    [AVISO RECITATION] pág {p_idx + 1}: usando texto embebido del PDF (pymupdf).")
                    page_mds.append(_fallback_single_page_text(p_idx))
            md = "\n\n".join(p for p in page_mds if p.strip())

        atomic_write_text(cache_file, md)

        issues = validate_markdown_latex(md)
        if issues:
            log(f"    [AVISO LaTeX en EN lote {batch_idx + 1}]: " + " | ".join(issues))
        else:
            log(f"  Lote {batch_idx + 1}/{num_batches} completado.")
        return batch_idx, md

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(pending)))) as pool:
            futures = [pool.submit(_process_extract_batch, item) for item in pending]
            for fut in as_completed(futures):
                idx, md = fut.result()
                results[idx] = md

    batch_texts = [results[i] for i in range(num_batches)]
    en_out = en_dir / f"{chapter}.md"
    atomic_write_text(en_out, "\n\n".join(batch_texts).strip() + "\n")
    log(f"  -> Guardado: {en_out}")
    return en_out


def translate_chapter(
    client,
    chapter: str,
    output_dir: Path,
    model: str,
    glossary_text: str,
    workers: int = 2,
    thinking_budget: int = 0,
    force: bool = False,
) -> Path:
    """Fase 2: Traduce un capítulo de inglés a español aplicando glosario y validación LaTeX."""
    cache_dir = output_dir / ".cache" / chapter
    en_file = output_dir / "en" / f"{chapter}.md"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if force:
        for old_cache in cache_dir.glob("es_batch_*.md"):
            old_cache.unlink(missing_ok=True)

    batch_en_files = sorted(cache_dir.glob("en_batch_*.md"))
    if batch_en_files:
        sources = [
            (f.stem.replace("en_batch_", ""), f.read_text(encoding="utf-8"))
            for f in batch_en_files
            if f.read_text(encoding="utf-8").strip()
        ]
    elif en_file.exists():
        chunks = split_markdown_into_chunks(en_file.read_text(encoding="utf-8"))
        sources = [(f"{idx + 1:03d}", chunk) for idx, chunk in enumerate(chunks)]
    else:
        raise FileNotFoundError(
            f"No se encontró contenido extraído para '{chapter}'. Ejecuta primero --step extract."
        )

    system_prompt = TRANSLATE_SYSTEM_PROMPT_TEMPLATE.format(glossary_lines=glossary_text)
    log(f"\n[TRADUCCIÓN] {chapter} ({len(sources)} lotes, hilos={workers}, modelo={model})")

    results: dict[int, str] = {}
    pending: list[tuple[int, str, str, Path]] = []
    for idx, (batch_tag, en_text) in enumerate(sources):
        cache_es = cache_dir / f"es_batch_{batch_tag}.md"
        cached_es = None if force else read_nonempty_cache(cache_es)
        if cached_es is not None:
            log(f"  Lote {batch_tag}: usando caché")
            results[idx] = cached_es
        else:
            pending.append((idx, batch_tag, en_text, cache_es))

    def _process_translate_batch(item: tuple[int, str, str, Path]) -> tuple[int, str]:
        idx, batch_tag, en_text, cache_es = item
        log(f"  Lote {batch_tag}: traduciendo al español...")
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

        raw_es = call_with_retry(_call, f"traducción {chapter} lote {batch_tag}")
        es_md = normalize_markdown_latex(strip_outer_markdown_fence(raw_es))
        atomic_write_text(cache_es, es_md)

        issues = validate_markdown_latex(es_md)
        warnings = compare_math_counts(en_text, es_md)
        for msg in issues:
            log(f"    [ERROR LaTeX lote {batch_tag}]: {msg}")
        for msg in warnings:
            log(f"    [AVISO comparación lote {batch_tag}]: {msg}")
        if not issues and not warnings:
            log(f"  Lote {batch_tag} traducido.")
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
    atomic_write_text(es_out, full_es)
    log(f"  -> Guardado: {es_out}")

    total_issues = validate_markdown_latex(full_es)
    if total_issues:
        log(f"  [REVISAR {es_out.name}]: " + " | ".join(total_issues))
    else:
        log(f"  [OK] Validación LaTeX superada para {es_out.name}")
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
    pages_per_batch: int,
    extract_model: str,
    translate_model: str,
    dpi: int,
    workers: int,
) -> None:
    """Muestra resumen de capítulos, lotes y estado de caché sin realizar llamadas a la API."""
    log("=== MODO DRY-RUN (sin llamadas a la API) ===")
    log(f"Modelos: extract={extract_model} | translate={translate_model} | DPI={dpi} | hilos={workers}")
    total_pages = 0
    total_batches = 0
    for pdf in pdfs:
        pages = get_pdf_page_count(pdf)
        cache_dir = output_dir / ".cache" / pdf.stem
        eff_ppb, reused = resolve_chapter_batch_size(cache_dir, pages, pages_per_batch, force=False)
        batches = math.ceil(pages / eff_ppb)
        en_cached = len([f for f in cache_dir.glob("en_batch_*.md") if read_nonempty_cache(f)]) if cache_dir.exists() else 0
        es_cached = len([f for f in cache_dir.glob("es_batch_*.md") if read_nonempty_cache(f)]) if cache_dir.exists() else 0
        total_pages += pages
        total_batches += batches
        note = f" (caché de {eff_ppb} págs/lote)" if reused else ""
        log(
            f"  - {pdf.name:12s} | {pages:3d} págs | {batches:2d} lotes "
            f"| caché EN: {en_cached:2d}/{batches:2d} | caché ES: {es_cached:2d}/{batches:2d}{note}"
        )
    log(f"Total: {len(pdfs)} capítulos, {total_pages} páginas, {total_batches} lotes.")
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


def check_pdf_compilation(output_dir: Path) -> int:
    """Valida compilación real Markdown -> LaTeX -> PDF usando pandoc + pdflatex."""
    pandoc, env = find_pandoc_and_tex_env()
    if not pandoc:
        log("Error: no se encontró 'pandoc' en PATH ni en RStudio.", err=True)
        return 1

    es_files = sorted(output_dir.glob("*_es.md"), key=natural_key)
    es_files = [f for f in es_files if f.name != "libro_completo_es.md"]
    if not es_files:
        log(f"No hay archivos *_es.md en {output_dir}.")
        return 0

    log("=== VALIDACIÓN DE COMPILACIÓN PDF (Pandoc + pdflatex) ===")
    exit_code = 0
    with tempfile.TemporaryDirectory() as tmpdir:
        for es_file in es_files:
            pdf_out = Path(tmpdir) / f"{es_file.stem}.pdf"
            cmd = [
                pandoc,
                str(es_file),
                "--from",
                "markdown+autolink_bare_uris+tex_math_single_backslash",
                "--pdf-engine",
                "pdflatex",
                "--variable",
                "geometry:margin=1in",
                "-o",
                str(pdf_out),
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode == 0 and pdf_out.exists():
                log(f"  [PDF OK]   {es_file.name} ({pdf_out.stat().st_size:,} bytes)")
            else:
                exit_code = 1
                log(f"  [PDF FAIL] {es_file.name}")
                err_lines = [ln for ln in (proc.stderr or proc.stdout).splitlines() if ln.strip()]
                for ln in err_lines[-8:]:
                    log(f"    {ln}")
    return exit_code


def run_repair_and_validate(output_dir: Path, repair: bool = False) -> int:
    """Valida (y opcionalmente repara con --repair) los archivos *_es.md existentes."""
    if repair and output_dir.exists():
        log("=== NORMALIZACIÓN / REPARACIÓN DE ARCHIVOS EXISTENTES ===")
        targets = list(output_dir.glob("*_es.md")) + list((output_dir / "en").glob("*.md")) + list((output_dir / ".cache").glob("*/*.md"))
        fixed_count = 0
        for path in targets:
            if not path.is_file():
                continue
            original = path.read_text(encoding="utf-8")
            cleaned = normalize_markdown_latex(original)
            if path.suffix == ".md" and not path.parent.name.startswith("cap"):
                cleaned += "\n"
            if cleaned != original:
                atomic_write_text(path, cleaned)
                fixed_count += 1
                log(f"  [REPARADO] {path.relative_to(output_dir)}")
        log(f"Archivos actualizados: {fixed_count}\n")

    log("=== VALIDACIÓN DE ARCHIVOS MARKDOWN + LATEX ===")
    es_files = sorted(output_dir.glob("*_es.md"), key=natural_key)
    es_files = [f for f in es_files if f.name != "libro_completo_es.md"]
    if not es_files:
        log(f"No hay archivos *_es.md en {output_dir}.")
        return 0

    exit_code = 0
    for es_file in es_files:
        chapter = es_file.stem.removesuffix("_es")
        es_text = es_file.read_text(encoding="utf-8")
        issues = validate_markdown_latex(es_text)
        en_file = output_dir / "en" / f"{chapter}.md"
        warnings = compare_math_counts(en_file.read_text(encoding="utf-8"), es_text) if en_file.exists() else []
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
        description="Convierte y traduce capítulos PDF de Modelos Lineales a Markdown + LaTeX usando Gemini API."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("Capitulos Originales"))
    parser.add_argument("--output-dir", type=Path, default=Path("Capitulos Traducidos"))
    parser.add_argument("--glossary", type=Path, default=Path("glosario.json"))
    parser.add_argument("--chapters", nargs="*", help="Nombres de capítulos sin .pdf (ej: cap1 cap2)")
    parser.add_argument("--step", choices=["all", "extract", "translate"], default="all")
    parser.add_argument("--extract-model", type=str, default=None, help="Sobrescribe GEMINI_MODEL_EXTRACT")
    parser.add_argument("--translate-model", type=str, default=None, help="Sobrescribe GEMINI_MODEL_TRANSLATE")
    parser.add_argument("--pages-per-batch", type=int, default=None, help="Páginas por lote en extracción")
    parser.add_argument("--dpi", type=int, default=None, help="Resolución PNG (por defecto: 180)")
    parser.add_argument("--workers", type=int, default=None, help="Lotes en paralelo (por defecto: 2)")
    parser.add_argument("--thinking-budget", type=int, default=None, help="Tokens de thinking (0 = desactivado)")
    parser.add_argument("--max-pages", type=int, default=None, help="Limita páginas por capítulo (útil para pruebas)")
    parser.add_argument("--merge", action="store_true", help="Une todos los *_es.md en libro_completo_es.md")
    parser.add_argument("--force", action="store_true", help="Ignora la caché del paso seleccionado y reprocesa")
    parser.add_argument("--dry-run", action="store_true", help="Muestra capítulos, páginas y caché sin llamar a la API")
    parser.add_argument("--validate-only", action="store_true", help="Valida LaTeX y Unicode en los *_es.md existentes")
    parser.add_argument("--repair", action="store_true", help="Limpia artefactos (\\hfill, Unicode, matrices anchas) y valida")
    parser.add_argument("--check-pdf", action="store_true", help="Valida compilación real a PDF con Pandoc + pdflatex")
    return parser.parse_args()


def main() -> int:
    t0 = time.perf_counter()
    if load_dotenv is not None:
        load_dotenv(override=True)

    args = parse_args()
    pages_per_batch = args.pages_per_batch or int(os.getenv("PAGES_PER_BATCH", "6"))
    dpi = args.dpi or int(os.getenv("RENDER_DPI", "180"))
    workers = args.workers or int(os.getenv("API_WORKERS", "2"))
    timeout_ms = int(os.getenv("GEMINI_TIMEOUT_MS", "120000"))
    thinking_budget = (
        args.thinking_budget if args.thinking_budget is not None else int(os.getenv("GEMINI_THINKING_BUDGET", "0"))
    )
    extract_model = args.extract_model or os.getenv("GEMINI_MODEL_EXTRACT", "gemini-3.6-flash")
    translate_model = args.translate_model or os.getenv("GEMINI_MODEL_TRANSLATE", "gemini-3.5-flash-lite")

    if pages_per_batch < 1 or dpi < 72 or workers < 1:
        log("Error: --pages-per-batch >= 1, --dpi >= 72 y --workers >= 1 son obligatorios.", err=True)
        return 1

    if args.validate_only or args.repair:
        rc = run_repair_and_validate(args.output_dir, repair=args.repair)
        if args.check_pdf and rc == 0:
            return check_pdf_compilation(args.output_dir)
        return rc

    if args.check_pdf:
        return check_pdf_compilation(args.output_dir)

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
        run_dry_run(pdfs, args.output_dir, pages_per_batch, extract_model, translate_model, dpi, workers)
        return 0

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "TU_CLAVE_AQUI":
        log(
            "Error: falta configurar GEMINI_API_KEY.\n"
            "Copia '.env.example' a '.env' y coloca tu clave real de Gemini API.",
            err=True,
        )
        return 1

    client = create_genai_client(api_key, timeout_ms=timeout_ms)
    glossary_text = load_glossary(args.glossary)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    es_outputs: list[Path] = []
    for pdf in pdfs:
        if args.step in ("all", "extract"):
            extract_chapter(
                client=client,
                pdf_path=pdf,
                output_dir=args.output_dir,
                model=extract_model,
                pages_per_batch=pages_per_batch,
                dpi=dpi,
                workers=workers,
                thinking_budget=thinking_budget,
                force=args.force,
                max_pages=args.max_pages,
            )
        if args.step in ("all", "translate"):
            es_out = translate_chapter(
                client=client,
                chapter=pdf.stem,
                output_dir=args.output_dir,
                model=translate_model,
                glossary_text=glossary_text,
                workers=workers,
                thinking_budget=thinking_budget,
                force=args.force,
            )
            es_outputs.append(es_out)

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
