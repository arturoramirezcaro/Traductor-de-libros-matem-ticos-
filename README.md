# Pipeline de Conversión y Traducción de Libro PDF a Markdown + LaTeX

Flujo automatizado en Python para transcribir capítulos académicos de **Modelos Lineales** desde archivos PDF (con ecuaciones, matrices, demostraciones y tablas) a **Markdown + LaTeX** y traducirlos al español técnico con consistencia terminológica, caché reanudable por lotes y validación automática.

---

## 1. Estructura del Proyecto

```text
Modelos lineales/
├── Capitulos Originales/          # Entrada (solo lectura): cap1.pdf ... cap10.pdf
├── Libra Original/                # Respaldo del libro completo en inglés (Libro en Ingles.pdf)
├── Capitulos Traducidos/          # Salida generada por el pipeline
│   ├── cap1_es.md                 # Capítulos finales traducidos y validados en español
│   ├── ...
│   ├── libro_completo_es.md       # Libro unificado en orden natural (al usar --merge)
│   ├── en/                        # Transcripciones completas en inglés (Markdown + LaTeX)
│   │   ├── cap1.md
│   │   └── ...
│   └── .cache/                    # Caché aislada por capítulo para reanudación exacta
│       └── cap1/
│           ├── meta.json          # Metadatos del loteo (pages_per_batch, dpi, target_pages)
│           ├── en_batch_001.md    # Lotes extraídos en inglés
│           └── es_batch_001.md    # Lotes traducidos al español
├── .venv/                         # Entorno virtual aislado de Python
├── .env                           # Configuración local privada (GEMINI_API_KEY, modelos, lotes)
├── .env.example                   # Plantilla pública de variables de entorno
├── .gitignore                     # Excluye .env, .venv/ y Capitulos Traducidos/.cache/
├── glosario.json                  # Diccionario técnico EN -> ES inyectado en la traducción
├── pipeline.py                    # Script principal del flujo de trabajo
├── requirements.txt               # Dependencias: pymupdf, google-genai, python-dotenv
└── README.md                      # Documentación general, arquitectura y referencia de funciones
```

---

## 2. Flujo de Trabajo (4 Fases)

```text
Capitulos Originales/capX.pdf
        │
        │  [Fase 1: Extracción] PyMuPDF renderiza lotes de N páginas en PNG
        │  + Gemini multimodal transcribe fielmente a Markdown + LaTeX (EN)
        ▼
Capitulos Traducidos/.cache/capX/en_batch_001..N.md  ──▶  Capitulos Traducidos/en/capX.md
        │
        │  [Fase 2: Traducción] Gemini traduce cada lote aplicando glosario.json
        │  sin modificar sintaxis Markdown ni expresiones LaTeX ($...$, $$...$$)
        ▼
Capitulos Traducidos/.cache/capX/es_batch_001..N.md
        │
        │  [Fase 3: Limpieza y Validación] Elimina artefactos (\hfill, notas meta,
        │  Unicode ajeno) y verifica balance de $, $$, \begin..\end y conteo EN vs ES
        ▼
Capitulos Traducidos/capX_es.md  ──[Fase 4: --merge]──▶  libro_completo_es.md
```

### ¿Por qué está separado en 2 etapas con caché por lotes?
* **Mayor precisión matemática:** separar el OCR multimodal (inglés) de la traducción (español) evita que el modelo altere subíndices, transpuestas o matrices mientras traduce, y permite usar un **modelo multimodal potente para extraer** y un **modelo rápido con cuota amplia para traducir**.
* **Reanudación sin pérdida ni sobrecosto:** cada lote terminado se escribe en disco de forma atómica (`atomic_write_text`). Si hay un corte de red o límite de cuota (`429`/`503`), al relanzar el comando se reutilizan los lotes ya guardados.
* **Protección de cachés previas:** cada capítulo guarda su configuración de particionado en `.cache/<cap>/meta.json` (o la infiere automáticamente si proviene de una ejecución anterior) para no truncar ni desalinear páginas si luego cambias `PAGES_PER_BATCH` en `.env`.
* **Compatible con OCR externo:** si generas `Capitulos Traducidos/en/capX.md` con otra herramienta, puedes ejecutar directamente `--step translate` y el programa dividirá el archivo sin cortar bloques matemáticos.

---

## 3. Funciones del Programa (`pipeline.py`)

### A. Utilidades generales y persistencia segura
* **`log(msg, err=False)`**: salida estándar/error sincronizada con `threading.Lock` y `flush=True` para mostrar el progreso en tiempo real durante la ejecución paralela.
* **`natural_key(path)`**: clave de ordenamiento natural para que `cap2.pdf` vaya antes que `cap10.pdf`.
* **`atomic_write_text(target, content)`**: escribe primero en un archivo temporal por hilo y luego reemplaza el destino de forma atómica, evitando archivos `.md` corruptos si se interrumpe con `Ctrl+C`.
* **`read_nonempty_cache(path)`**: recupera un lote en caché únicamente si existe y no está vacío.
* **`load_glossary(glossary_path)`**: carga `glosario.json` y construye las reglas terminológicas inglés → español para el *system prompt*.

### B. Limpieza, fragmentación y validación Markdown + LaTeX
* **`strip_outer_markdown_fence(text)`**: elimina bloques envolventes ```` ```markdown ... ``` ```` si el LLM los añade alrededor de toda la respuesta.
* **`normalize_markdown_latex(text)`** junto con **`_fix_tags_inside_envs()`**, **`_merge_multiple_tags_in_display_math()`** y **`_fix_wide_matrices()`**: limpia comandos incompatibles con visores Markdown/KaTeX (`\hfill`), notas meta del traductor (`*(Nota: ...)*`), caracteres alucinados en alfabetos no latinos, dobles superíndices (`\chi^2'` → `\chi^{2\prime}`), mueve `\tag{...}` fuera de `aligned`/`gathered`/`array`/`cases`, fusiona múltiples `\tag` en un mismo `$$...$$`, convierte matrices de >10 columnas a `array` y evita trampas de `multiline_tables` en Pandoc.
* **`mask_code_regions(text)`**: oculta temporalmente bloques ```` ``` ```` y código en línea `` `...` `` para que el validador matemático no marque falsos positivos.
* **`extract_latex_env_counts(text)`**: cuenta la frecuencia de entornos `\begin{...}` (ej. `bmatrix`, `aligned`).
* **`validate_markdown_latex(text)`**: verifica que `$$` y `$` tengan conteo par, valida mediante una pila que cada `\begin{env}` cierre con su `\end{env}` correspondiente (indicando línea aproximada ante fallos) y comprueba que no queden caracteres Unicode ajenos.
* **`compare_math_counts(en_text, es_text)`**: compara el número de bloques `$$...$$` y de entornos `\begin{...}` entre la versión en inglés y la traducida para advertir si se omitió o duplicó alguna ecuación.
* **`_split_safe_paragraphs(text)`** y **`split_markdown_into_chunks(text, max_chars=9000)`**: dividen archivos Markdown externos por encabezados (`#`, `##`, `###`) y párrafos asegurándose de **nunca cortar a la mitad** un bloque `$$...$$`, un entorno `\begin{...}...\end{...}` ni un bloque de código.

### C. Procesamiento PDF y control de lotes
* **`get_pdf_page_count(pdf_path)`**: obtiene el total de páginas del PDF con `PyMuPDF`.
* **`render_pdf_batch_png(pdf_path, start_page, end_page, dpi)`**: rasteriza un lote de páginas a bytes PNG en memoria a la resolución indicada (`RENDER_DPI`).
* **`resolve_chapter_batch_size(cache_dir, target_pages, requested_ppb, force)`** y **`save_chapter_cache_meta(...)`**: leen, infieren o guardan `meta.json` por capítulo para garantizar consistencia de lotes entre ejecuciones.

### D. Cliente Gemini API y resiliencia ante errores
* **`create_genai_client(api_key, timeout_ms)`**: crea el cliente oficial `google-genai` con *timeout* HTTP explícito.
* **`extract_response_text(resp)`**: obtiene el texto útil ignorando partes internas de razonamiento (`thought`) o reporta el `finish_reason` / `prompt_feedback` exacto si la respuesta llega vacía.
* **`generate_content_safe(...)`**: envía `thinking_config` cuando aplica y memoriza automáticamente en `_MODELS_WITHOUT_THINKING` los modelos que no lo soportan (ej. modelos *Flash Lite*), evitando peticiones fallidas repetidas (`400 INVALID_ARGUMENT`).
* **`parse_retry_delay_seconds(error_msg)`** y **`call_with_retry(fn, description, max_retries=5)`**: aplican *backoff* exponencial ante errores transitorios (`500`, `503`, timeouts), respetan el `retryDelay` exacto sugerido por la API en límites por minuto (`429` RPM) y **abortan de inmediato** sin desperdiciar intentos cuando se trata de cuota diaria agotada (`GenerateRequestsPerDay`) o bloqueo de contenido.

### E. Orquestación y comandos de mantenimiento
* **`extract_chapter(...)`**: ejecuta la Fase 1 en paralelo (`ThreadPoolExecutor`), guarda `en_batch_XXX.md` y ensambla `en/<cap>.md`.
* **`translate_chapter(...)`**: ejecuta la Fase 2 en paralelo con `glosario.json`, guarda `es_batch_XXX.md`, valida cada lote y ensambla `<cap>_es.md`.
* **`merge_chapters(es_files, output_dir)`**: une todos los `<cap>_es.md` existentes en `libro_completo_es.md`.
* **`run_dry_run(...)`**: inspecciona PDFs, páginas, modelos configurados y progreso en caché sin gastar llamadas de API.
* **`run_repair_and_validate(output_dir, repair)`**: audita los capítulos traducidos (`--validate-only`) o limpia/normaliza archivos existentes y su caché en disco (`--repair`).
* **`find_pandoc_and_tex_env()`** y **`check_pdf_compilation(output_dir)`**: localizan `pandoc` (en `PATH` o RStudio) y `TinyTeX`, y compilan cada `*_es.md` a PDF temporal con `pdflatex` (`--check-pdf`) para garantizar 0 errores de LaTeX.
* **`parse_args()`** y **`main()`**: interfaz CLI, validación de parámetros y medición del tiempo total.

---

## 4. Instalación y Configuración

```powershell
cd "C:\Users\russe\Downloads\Modelos lineales"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edita `.env` con tu clave `GEMINI_API_KEY`. Estrategia híbrida recomendada para **Plan Gratuito**:
* `GEMINI_MODEL_EXTRACT=gemini-3.6-flash` (o `gemini-3.8-flash` / `gemini-3-flash`, 20 req/día cada uno, alta fidelidad en matrices).
* `GEMINI_MODEL_TRANSLATE=gemini-3.5-flash-lite` (o `gemini-3.1-flash-lite`, 500 req/día, ideal para traducir el Markdown ya extraído).
* `PAGES_PER_BATCH=6` y `API_WORKERS=2` (cada capítulo consume entre 5 y 15 peticiones de extracción, entrando holgadamente en la cuota diaria gratuita).

---

## 5. Comandos de Uso

> **Recomendación en Windows (PowerShell o CMD):** invoca `.\.venv\Scripts\python.exe` para asegurar que siempre se use el entorno virtual del proyecto.

Ver estado de capítulos, páginas, modelos y caché sin llamar a la API:
```powershell
.\.venv\Scripts\python.exe pipeline.py --dry-run
```

Procesar un capítulo completo (extracción + traducción + validación):
```powershell
.\.venv\Scripts\python.exe pipeline.py --chapters cap2
```

Cambiar temporalmente el modelo de extracción desde la terminal (por ejemplo, para rotar cuota diaria):
```powershell
.\.venv\Scripts\python.exe pipeline.py --chapters cap3 --extract-model gemini-3-flash
```

Ejecutar únicamente extracción o únicamente traducción:
```powershell
.\.venv\Scripts\python.exe pipeline.py --chapters cap2 --step extract
.\.venv\Scripts\python.exe pipeline.py --chapters cap2 --step translate
```

Hacer una prueba rápida con las primeras páginas de un capítulo:
```powershell
.\.venv\Scripts\python.exe pipeline.py --chapters cap4 --max-pages 6
```

Validar balance LaTeX y caracteres Unicode en los capítulos ya traducidos:
```powershell
.\.venv\Scripts\python.exe pipeline.py --validate-only
```

Limpiar artefactos automáticamente en archivos existentes, revalidar y comprobar compilación real a PDF (`pandoc` + `pdflatex`):
```powershell
.\.venv\Scripts\python.exe pipeline.py --repair --check-pdf
```

Unir todos los capítulos traducidos hasta el momento en `libro_completo_es.md`:
```powershell
.\.venv\Scripts\python.exe pipeline.py --step translate --chapters cap1 --merge
```

Reprocesar un capítulo desde cero ignorando su caché:
```powershell
.\.venv\Scripts\python.exe pipeline.py --chapters cap2 --force
```

---

## 6. Visualización y Exportación (RStudio, VS Code, Obsidian)

* **RStudio (HTML rápido):** abre `Capitulos Traducidos/cap1_es.md` y pulsa **`Preview`** (`Ctrl + Shift + K`) o cambia al modo **`Visual`** (`Ctrl + Shift + F4`).
* **RStudio / Quarto (PDF):** si compilas a PDF con Pandoc/LaTeX, se recomienda elegir el motor **`xelatex`** (en lugar de `pdflatex`) para soporte completo de caracteres Unicode en español.
* **VS Code / Obsidian:** abre `cap1_es.md` con vista previa Markdown (`Ctrl + Shift + V` en VS Code) o abre la carpeta `Capitulos Traducidos` como bóveda en Obsidian para lectura con KaTeX/MathJax nativo.
